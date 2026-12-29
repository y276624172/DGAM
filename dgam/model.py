"""DGAM final model (model-only release).

Compression is fixed to ``legacy_full_mask``:

* the encoder keeps the top-k entries (selected from CBAM weights) and sends
  the full ``[B, L]`` masked vector through the complex channel;
* the boolean selection mask is returned as side information and re-applied
  at the receiver before decoding (re-zeroing channel noise on dropped
  positions);
* power normalisation is performed by :func:`channel.Channel` over the whole
  ``[B, L]`` vector.

The default architecture values below match the final training
configuration.  If a checkpoint was trained with non-default options, pass
the same values explicitly.
"""

import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .channel import Channel
from .gdn import GDN
from .vit import PatchEmbed, Block


class EnhancedChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16, max_snr=20, min_hidden=0,
                 snr_bias=False):
        super().__init__()
        self.in_channels = in_channels
        hidden = max(in_channels // reduction, min_hidden, 1)
        self.hidden_channels = hidden
        self.channel_fc = nn.Sequential(
            nn.Conv2d(in_channels + 1, hidden, 1),
            nn.SiLU(),
            nn.Conv2d(hidden, in_channels, 1))
        self.snr_processor = nn.Sequential(
            nn.Linear(in_channels, hidden), nn.ReLU(),
            nn.Linear(hidden, in_channels))
        # Direct SNR -> per-channel bias on the attention logits.
        self.snr_bias = snr_bias
        if snr_bias:
            self.snr_bias_fc = nn.Sequential(
                nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, in_channels)
            )
            nn.init.zeros_(self.snr_bias_fc[-1].weight)
            nn.init.zeros_(self.snr_bias_fc[-1].bias)

    def forward(self, x, snr):
        snr = snr.unsqueeze(-1).unsqueeze(-1).to(x.device)

        # Channel attention
        avg_pool = F.adaptive_avg_pool2d(x, 1)
        max_pool = F.adaptive_max_pool2d(x, 1)
        avg_pool_snr = torch.cat([snr, avg_pool], dim=1)
        max_pool_snr = torch.cat([snr, max_pool], dim=1)
        channel_attn = self.channel_fc(avg_pool_snr) + self.channel_fc(max_pool_snr)
        if self.snr_bias:
            snr_in = snr.view(-1, 1).to(dtype=x.dtype)
            channel_attn = channel_attn + self.snr_bias_fc(snr_in)[:, :, None, None]

        return torch.sigmoid(channel_attn)


class EnhancedSpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        # Standard CBAM spatial attention: only avg and max maps are used.
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2)

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_attn = self.conv(torch.cat([avg_out, max_out], dim=1))

        return torch.sigmoid(spatial_attn)


class EnhancedCBAM(nn.Module):
    def __init__(self, channels, reduction=16, use_cr_conditioning=False,
                 min_hidden=0, snr_bias=False):
        super().__init__()
        self.channel_att = EnhancedChannelAttention(
            channels, reduction, min_hidden=min_hidden, snr_bias=snr_bias)
        self.spatial_att = EnhancedSpatialAttention()
        self.use_cr_conditioning = use_cr_conditioning
        if use_cr_conditioning:
            # CR -> (scale, shift) per channel; zero-initialised.
            self.cr_mod = nn.Sequential(
                nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, channels * 2)
            )
            nn.init.zeros_(self.cr_mod[-1].weight)
            nn.init.zeros_(self.cr_mod[-1].bias)

    def forward(self, x, snr, return_channel_att=False, cr=None):
        if self.use_cr_conditioning and cr is not None:
            cr_in = cr.to(device=x.device, dtype=x.dtype).view(-1, 1)
            gamma, beta = self.cr_mod(cr_in).chunk(2, dim=-1)
            x = x * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        # Channel attention
        channel_weight = self.channel_att(x, snr)
        x = x * channel_weight
        # Spatial attention
        spatial_weight = self.spatial_att(x)
        x = x * spatial_weight
        if return_channel_att:
            return x, channel_weight, spatial_weight
        else:
            return x


class FeatureCompression(nn.Module):
    """CBAM-weight top-k feature compression with receiver-side mask re-zeroing.

    The returned feature tensor keeps the full ``[B, L]`` layout (3072 for
    the CIFAR-10 configuration): positions not selected by top-k are zero.
    The boolean mask is returned separately so the receiver can re-apply it
    to the channel output and zero the noise at dropped positions.
    """

    def __init__(self, threshold=0.4):
        super(FeatureCompression, self).__init__()
        self.threshold = threshold
        self.flatten = nn.Flatten()

    def forward(self, features, channel_weight, spatial_weight, cr=None):
        # features: [B, L] flattened from [B, C, H, W]
        # channel_weight: [B, C, 1, 1]
        # spatial_weight: [B, 1, H, W]
        _, C, _, _ = channel_weight.shape
        spatial_weight = spatial_weight.repeat(1, C, 1, 1)
        weight = spatial_weight * channel_weight  # [B, C, H, W]
        weight = self.flatten(weight)             # [B, C*H*W]

        B, L = weight.shape
        CR_sets = (1/3, 1/6, 1/12)
        if cr is None:
            cr = random.choice(CR_sets)
        if not 0 < cr <= 1:
            raise ValueError(f"cr must be in (0, 1], got {cr}")
        len_keep = max(1, min(int(L * cr), L))

        top_idx = torch.topk(weight, k=len_keep, dim=1, largest=True).indices
        mask = torch.zeros(B, L, dtype=torch.bool, device=weight.device)
        mask.scatter_(1, top_idx, True)

        CR = mask.sum(dim=1, keepdim=True).to(features.dtype) / L
        compressed_features = features * mask.to(features.dtype)
        return compressed_features, mask, CR


def conv(in_channels, out_channels, kernel_size=3, stride=1, padding=1):
    return nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False)


def deconv(in_channels, out_channels, kernel_size=3, stride=1, padding=1, output_padding=0):
    return nn.ConvTranspose2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, output_padding=output_padding, bias=False)


class conv_ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, use_conv1x1=False, kernel_size=3, stride=1, padding=1):
        super(conv_ResBlock, self).__init__()
        self.conv1 = conv(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.conv2 = conv(out_channels, out_channels, kernel_size=1, stride=1, padding=0)
        self.gdn1 = GDN(out_channels)
        self.gdn2 = GDN(out_channels)
        self.prelu = nn.PReLU()
        self.use_conv1x1 = use_conv1x1
        if use_conv1x1:
            self.conv3 = conv(in_channels, out_channels, kernel_size=1, stride=stride, padding=0)

    def forward(self, x, snr=None):
        out = self.conv1(x)
        out = self.gdn1(out)
        out = self.prelu(out)
        out = self.conv2(out)
        out = self.gdn2(out)
        if self.use_conv1x1:
            x = self.conv3(x)
        out = out + x
        out = self.prelu(out)
        return out


class deconv_ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, use_deconv1x1=False, kernel_size=3, stride=1, padding=1, output_padding=0):
        super(deconv_ResBlock, self).__init__()
        self.deconv1 = deconv(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.deconv2 = deconv(out_channels, out_channels, kernel_size=1, stride=1, padding=0, output_padding=0)
        self.gdn1 = GDN(out_channels)
        self.gdn2 = GDN(out_channels)
        self.prelu = nn.PReLU()
        self.Tanh = nn.Tanh()
        self.Sigmoid = nn.Sigmoid()
        self.use_deconv1x1 = use_deconv1x1
        if use_deconv1x1:
            self.deconv3 = deconv(in_channels, out_channels, kernel_size=1, stride=stride, padding=0, output_padding=output_padding)

    def forward(self, x, activate_func='prelu'):
        out = self.deconv1(x)
        out = self.gdn1(out)
        out = self.prelu(out)
        out = self.deconv2(out)
        out = self.gdn2(out)
        if self.use_deconv1x1:
            x = self.deconv3(x)
        out = out + x
        if activate_func == 'prelu':
            out = self.prelu(out)
        elif activate_func == 'sigmoid':
            out = self.Sigmoid(out)
        return out


class Encoder(nn.Module):
    def __init__(self, enc_shape, kernel_sz, Nc_conv, threshold=0.3,
                 snr_modulation=False, cbam_reduction=16, cbam_min_hidden=0,
                 snr_bias=False):
        super(Encoder, self).__init__()
        enc_N = enc_shape[0]
        padding_L = (kernel_sz - 1) // 2

        # Convolutional residual branch
        self.conv1 = conv_ResBlock(3, Nc_conv, use_conv1x1=True, kernel_size=kernel_sz, stride=2, padding=padding_L)
        self.conv2 = conv_ResBlock(Nc_conv, Nc_conv, use_conv1x1=True, kernel_size=kernel_sz, stride=2, padding=padding_L)
        self.conv3 = conv_ResBlock(Nc_conv, Nc_conv, use_conv1x1=False, kernel_size=kernel_sz, stride=1, padding=padding_L)
        self.conv4 = conv_ResBlock(Nc_conv, Nc_conv, use_conv1x1=False, kernel_size=kernel_sz, stride=1, padding=padding_L)
        self.conv5 = conv_ResBlock(Nc_conv, enc_N, use_conv1x1=True, kernel_size=kernel_sz, stride=1, padding=padding_L)

        # SNR-aware CBAM modules
        self.cbam1 = EnhancedCBAM(Nc_conv, reduction=cbam_reduction,
                                  min_hidden=cbam_min_hidden, snr_bias=snr_bias)
        self.cbam2 = EnhancedCBAM(Nc_conv, reduction=cbam_reduction,
                                  min_hidden=cbam_min_hidden, snr_bias=snr_bias)
        self.cbam3 = EnhancedCBAM(Nc_conv, reduction=cbam_reduction,
                                  min_hidden=cbam_min_hidden, snr_bias=snr_bias)
        self.cbam4 = EnhancedCBAM(Nc_conv, reduction=cbam_reduction,
                                  min_hidden=cbam_min_hidden, snr_bias=snr_bias)
        self.cbam5 = EnhancedCBAM(enc_N, reduction=cbam_reduction,
                                  min_hidden=cbam_min_hidden, snr_bias=snr_bias)

        # Multi-head attention branch (parallel to conv branch)
        self.attention_branch = VisionTransformerEncoder(
            img_size=32,
            patch_size=4,
            in_chans=3,
            embed_dim=256,
            depth=4,
            num_heads=4,
            snr_modulation=snr_modulation)

        # Feature compression (legacy_full_mask)
        self.feature_compression = FeatureCompression(threshold)
        self.flatten = nn.Flatten()

    def forward(self, x, snr, cr=None):
        # Convolutional residual branch
        conv_out = self.conv1(x)
        conv_out = self.cbam1(conv_out, snr)
        conv_out = self.conv2(conv_out)
        conv_out = self.cbam2(conv_out, snr)
        conv_out = self.conv3(conv_out)
        conv_out = self.cbam3(conv_out, snr)
        conv_out = self.conv4(conv_out)
        conv_out = self.cbam4(conv_out, snr)

        # Multi-head attention branch
        attention_out = self.attention_branch(x, snr)
        B, L, C = attention_out.shape
        attention_out = attention_out.permute(0, 2, 1).reshape(B, C, 8, 8)

        # Feature fusion
        fused_features = conv_out + attention_out

        # Final conv + CBAM
        out = self.conv5(fused_features)
        out, channel_weight, spatial_weight = self.cbam5(out, snr, return_channel_att=True)

        # Feature compression: full masked vector + mask + actual CR
        out = self.flatten(out)
        out, mask, CR = self.feature_compression(
            out, channel_weight, spatial_weight, cr=cr)

        return out, mask, CR


class RefinementHead(nn.Module):
    """Small residual conv head applied after the decoder.

    The last conv is zero-initialised, so the head starts as an identity
    mapping and can be added to a pre-trained decoder for fine-tuning.
    """

    def __init__(self, channels=3, hidden=16):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, hidden, kernel_size=3, padding=1)
        self.act = nn.PReLU()
        self.conv2 = nn.Conv2d(hidden, channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x):
        return x + self.conv2(self.act(self.conv1(x)))


class Decoder(nn.Module):
    def __init__(self, enc_shape, kernel_sz, Nc_deconv,
                 output_activation='sigmoid', cr_conditioning=False,
                 cbam_reduction=16, cbam_min_hidden=0, snr_bias=False):
        super(Decoder, self).__init__()
        if output_activation not in ('sigmoid', 'linear'):
            raise ValueError(
                f"output_activation must be 'sigmoid' or 'linear', got {output_activation!r}"
            )
        self.enc_shape = enc_shape
        self.output_activation = output_activation
        padding_L = (kernel_sz - 1) // 2
        self.deconv1 = deconv_ResBlock(self.enc_shape[0], Nc_deconv, use_deconv1x1=True, kernel_size=kernel_sz, stride=2, padding=padding_L, output_padding=1)
        self.deconv2 = deconv_ResBlock(Nc_deconv, Nc_deconv, use_deconv1x1=True, kernel_size=kernel_sz, stride=2, padding=padding_L, output_padding=1)
        self.deconv3 = deconv_ResBlock(Nc_deconv, Nc_deconv, use_deconv1x1=False, kernel_size=kernel_sz, stride=1, padding=padding_L)
        self.deconv4 = deconv_ResBlock(Nc_deconv, Nc_deconv, use_deconv1x1=False, kernel_size=kernel_sz, stride=1, padding=padding_L)
        self.deconv5 = deconv_ResBlock(Nc_deconv, 3, use_deconv1x1=True, kernel_size=kernel_sz, stride=1, padding=padding_L)

        # SNR-aware (and optionally CR-conditioned) CBAM modules
        self.cbam1 = EnhancedCBAM(
            self.enc_shape[0], reduction=cbam_reduction,
            use_cr_conditioning=cr_conditioning, min_hidden=cbam_min_hidden,
            snr_bias=snr_bias)
        self.cbam2 = EnhancedCBAM(
            Nc_deconv, reduction=cbam_reduction,
            use_cr_conditioning=cr_conditioning, min_hidden=cbam_min_hidden,
            snr_bias=snr_bias)
        self.cbam3 = EnhancedCBAM(
            Nc_deconv, reduction=cbam_reduction,
            use_cr_conditioning=cr_conditioning, min_hidden=cbam_min_hidden,
            snr_bias=snr_bias)
        self.cbam4 = EnhancedCBAM(
            Nc_deconv, reduction=cbam_reduction,
            use_cr_conditioning=cr_conditioning, min_hidden=cbam_min_hidden,
            snr_bias=snr_bias)
        self.cbam5 = EnhancedCBAM(
            Nc_deconv, reduction=cbam_reduction,
            use_cr_conditioning=cr_conditioning, min_hidden=cbam_min_hidden,
            snr_bias=snr_bias)

    def forward(self, x, snr, cr=None):
        out = x.view(-1, self.enc_shape[0], self.enc_shape[1], self.enc_shape[2])
        out = self.cbam1(out, snr, cr=cr)
        out = self.deconv1(out)
        out = self.cbam2(out, snr, cr=cr)
        out = self.deconv2(out)
        out = self.cbam3(out, snr, cr=cr)
        out = self.deconv3(out)
        out = self.cbam4(out, snr, cr=cr)
        out = self.deconv4(out)
        out = self.cbam5(out, snr, cr=cr)
        out = self.deconv5(out, self.output_activation)

        return out


# SNR range (dB) used to normalise the SNR conditioning input of the network.
SNR_MIN_DB = -3.0
SNR_MAX_DB = 24.0


class AISC(nn.Module):
    """Deep JSCC model used by DGAM (final model-only release).

    Defaults correspond to the final training configuration:

    * ``output_activation='linear'``;
    * ``refine_hidden=16`` (post-decoder residual refinement head);
    * ``cr_conditioning=True`` (CR-FiLM in the decoder CBAM blocks);
    * ``snr_modulation=True`` (SNR-AdaLN in the ViT blocks);
    * ``cbam_reduction=8`` and ``cbam_min_hidden=8``;
    * ``snr_bias=True`` (direct SNR bias on the channel-attention logits).

    Feature compression is fixed to ``legacy_full_mask``: the encoder sends
    the full 3072-dimensional masked vector and returns the boolean mask; the
    decoder re-applies the mask before decoding.  If a checkpoint was trained
    with different architecture options, pass the same values explicitly.
    """

    def __init__(self, enc_shape, Kernel_sz, Nc, *,
                 output_activation='linear', refine_hidden=16,
                 cr_conditioning=True, snr_modulation=True,
                 cbam_reduction=8, cbam_min_hidden=8, snr_bias=True):
        super(AISC, self).__init__()
        self.encoder = Encoder(enc_shape, Kernel_sz, Nc,
                               snr_modulation=snr_modulation,
                               cbam_reduction=cbam_reduction,
                               cbam_min_hidden=cbam_min_hidden,
                               snr_bias=snr_bias)
        self.decoder = Decoder(enc_shape, Kernel_sz, Nc,
                               output_activation=output_activation,
                               cr_conditioning=cr_conditioning,
                               cbam_reduction=cbam_reduction,
                               cbam_min_hidden=cbam_min_hidden,
                               snr_bias=snr_bias)
        self.refiner = (
            RefinementHead(3, refine_hidden)
            if refine_hidden and refine_hidden > 0 else None
        )

    def decode(self, z, snr, cr=None, mask=None):
        """Decode a received latent.

        Args:
            z: full latent tensor ``[B, L]`` (e.g. channel output).
            snr: per-sample SNR in dB, shape ``(B, 1)``.
            cr: actual compression ratio, shape ``(B, 1)``.
            mask: optional boolean mask ``[B, L]``; if given, dropped
                positions are re-zeroed before entering the decoder.
        """
        if mask is not None:
            z = z * mask.to(z.dtype)
        snr_norm = (snr - SNR_MIN_DB) / (SNR_MAX_DB - SNR_MIN_DB)
        out = self.decoder(z, snr_norm, cr=cr)
        if self.refiner is not None:
            out = self.refiner(out)
        return out

    def forward(self, x, snr, channel_type='AWGN', cr=None, **channel_kwargs):
        """Encode, transmit over the channel and decode.

        Args:
            x: input images, shape ``(B, 3, 32, 32)``.
            snr: per-sample channel SNR in dB, shape ``(B, 1)``.
            channel_type: ``'AWGN'`` or ``'Fading'``.
            cr: optional compression ratio in (0, 1].  ``None`` keeps the
                random choice from (1/3, 1/6, 1/12); pass e.g. ``1/3`` for
                deterministic evaluation.
            **channel_kwargs: forwarded to :func:`channel.Channel`
                (``P``, ``generator``).

        Returns:
            ``(reconstruction, transmitted_latent, compression_ratio, mask)``;
            the transmitted latent is the full masked ``[B, L]`` encoder
            output before the channel, ``mask`` is the boolean ``[B, L]``
            top-k selection mask to be used by the decoder.
        """
        snr_norm = (snr - SNR_MIN_DB) / (SNR_MAX_DB - SNR_MIN_DB)
        z, mask, compression_ratio = self.encoder(x, snr_norm, cr=cr)

        # The channel gets the true SNR in dB; only the conditioning input of
        # the encoder/decoder is normalised to [0, 1].
        z_rx = Channel(z, snr, channel_type, **channel_kwargs)
        out = self.decode(z_rx, snr, cr=compression_ratio, mask=mask)

        return out, z, compression_ratio, mask


class VisionTransformerEncoder(nn.Module):
    def __init__(self, img_size=64, patch_size=8, in_chans=3, embed_dim=384,
                 depth=3, num_heads=8, mlp_ratio=4., norm_layer=nn.LayerNorm,
                 snr_modulation=False):
        super(VisionTransformerEncoder, self).__init__()

        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches

        self.snr_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim), requires_grad=False)

        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True, qk_scale=None,
                  norm_layer=norm_layer, use_snr_mod=snr_modulation)
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)

        self.initialize_weights()

    def initialize_weights(self):
        # initialize (and freeze) pos_embed by sin-cos embedding
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.patch_embed.num_patches ** .5), cls_token=False)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # initialize patch_embed like nn.Linear (instead of nn.Conv2d)
        w = self.patch_embed.proj.weight.data
        torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))

        torch.nn.init.normal_(self.snr_token, std=.02)

        # initialize nn.Linear and nn.LayerNorm
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x, snr):
        x = self.patch_embed(x)

        x = x + self.pos_embed

        for blk in self.blocks:
            x = blk(x, snr)
        x = self.norm(x)

        return x


def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
    """2-D sin-cos positional embedding.

    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or
               [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)

    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1)  # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out)  # (M, D/2)
    emb_cos = np.cos(out)  # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb
