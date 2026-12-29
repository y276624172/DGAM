"""Complex baseband channel models for DGAM.

The encoder produces a real latent vector ``z`` of shape ``(B, L)`` with
``L`` even.  It is interpreted as ``K = L // 2`` complex symbols::

    s = z[..., :K] + 1j * z[..., K:]

The first half of the vector is the in-phase (real) part and the second
half is the quadrature (imaginary) part.

Two channels are supported:

* ``AWGN``   -- additive white Gaussian noise;
* ``Fading`` -- i.i.d. Rayleigh flat fading with perfect receiver-side CSI
  (zero-forcing equalisation ``y / h``).

Power and SNR convention
------------------------
After :func:`normalize_power` each sample is scaled so that the average
power of the real component (and of the imaginary component) is ``P``.
The average complex symbol power is therefore ``2 * P``.  The complex
noise power is ``N0 = 2 * P / gamma`` with ``gamma = 10 ** (snr_db / 10)``,
so that the receive SNR is exactly ``snr_db``::

    10 * log10(2P / N0) = snr_db

The real and imaginary noise components are independent, each with
variance ``P / gamma``.  With ``P = 1`` the AWGN branch has exactly the
same distribution as the original real-valued ``AWGN_channel`` and keeps
the latent scale the decoder was trained on.

For ``Fading`` every complex symbol is independently multiplied by
``h ~ CN(0, 1)`` (unit average power, i.e. real/imaginary parts have
variance 1/2).  The receiver is assumed to know ``h`` and applies
zero-forcing equalisation::

    y = (h * s + n) / h = s + n / h

Because ``E|h|^2 = 1``, ``snr_db`` is the average receive SNR before
equalisation, with the same noise normalisation as the AWGN branch.
"""

import math

import torch

__all__ = ["Channel", "SUPPORTED_CHANNELS", "normalize_power"]

SUPPORTED_CHANNELS = ("AWGN", "Fading")


def _to_complex(z):
    """(..., 2K) real tensor -> (..., K) complex tensor (first half I, second half Q)."""
    if z.size(-1) % 2 != 0:
        raise ValueError(
            f"Channel expects an even last dimension, got {z.size(-1)}"
        )
    half = z.size(-1) // 2
    return torch.complex(z[..., :half], z[..., half:])


def _to_real(y):
    """(..., K) complex tensor -> (..., 2K) real tensor [real part, imag part]."""
    return torch.cat((y.real, y.imag), dim=-1)


def normalize_power(s, power=1.0):
    """Scale complex symbols per sample to the average symbol power ``power``.

    Args:
        s: complex tensor of shape ``(B, K)``.
        power: target value of ``E[|s|**2]``, must be positive.

    Returns:
        Complex tensor with the same shape as ``s``.
    """
    if power <= 0:
        raise ValueError(f"power must be positive, got {power}")
    avg_power = s.abs().square().mean(dim=-1, keepdim=True)
    eps = torch.finfo(avg_power.dtype).tiny
    return s * torch.sqrt(power / avg_power.clamp_min(eps))


def _gamma(snr_db, s):
    """Linear SNR ``10 ** (snr_db / 10)`` broadcastable against ``s``."""
    snr = torch.as_tensor(snr_db, device=s.device)
    if snr.ndim == 1 and snr.shape[0] == s.shape[0]:
        snr = snr.unsqueeze(-1)
    return torch.pow(10.0, snr.to(s.real.dtype) / 10.0)


def _complex_noise(s, power, gamma, generator=None):
    """Complex Gaussian noise CN(0, 2*power/gamma), i.e. I/Q variance power/gamma."""
    std = torch.sqrt(power / gamma)
    real_shape = s.real.shape
    real = torch.randn(
        real_shape, dtype=s.real.dtype, device=s.device, generator=generator
    ) * std
    imag = torch.randn(
        real_shape, dtype=s.real.dtype, device=s.device, generator=generator
    ) * std
    return torch.complex(real, imag)


def _rayleigh_gain(s, generator=None):
    """i.i.d. complex Gaussian ``h ~ CN(0, 1)`` (each part has variance 1/2)."""
    scale = 1.0 / math.sqrt(2.0)
    real = torch.randn(
        s.real.shape, dtype=s.real.dtype, device=s.device, generator=generator
    ) * scale
    imag = torch.randn(
        s.real.shape, dtype=s.real.dtype, device=s.device, generator=generator
    ) * scale
    return torch.complex(real, imag)


def Channel(
    z,
    snr_db,
    channel_type="AWGN",
    *,
    P=1.0,
    generator=None,
):
    """Send real-valued latent ``z`` through a complex channel.

    Args:
        z: real tensor ``(B, L)`` with even ``L``; the first and second
            halves are the real and imaginary parts of ``K = L / 2``
            complex symbols.
        snr_db: per-sample channel SNR in **dB** (``(B, 1)``, ``(B,)`` or a
            scalar).  This is the raw channel SNR -- network conditioning
            should be normalised separately.
        channel_type: ``"AWGN"`` or ``"Fading"``.
        P: power of the real (or imaginary) component after normalisation.
            The average complex symbol power is ``2 * P``.  ``P = 1`` keeps
            the scale of the original DGAM latent representation.
        generator: optional ``torch.Generator`` used for the channel
            randomness (noise and Rayleigh gains), for reproducible
            evaluation.

    Returns:
        Real tensor with the same shape and dtype as ``z``.

    Raises:
        ValueError: unknown ``channel_type``, odd latent dimension or a
            non-positive ``P``.
        TypeError: ``z`` is not a floating point tensor.
    """
    if channel_type not in SUPPORTED_CHANNELS:
        raise ValueError(
            f"Unsupported channel_type {channel_type!r}; "
            f"supported channels are {SUPPORTED_CHANNELS}"
        )
    if z.size(-1) % 2 != 0:
        raise ValueError(
            f"Channel expects an even last dimension, got {z.size(-1)}"
        )
    if P <= 0:
        raise ValueError(f"P must be positive, got {P}")
    if not z.is_floating_point():
        raise TypeError(f"Channel expects a floating point tensor, got {z.dtype}")

    # Complex ops are not reliably supported in half precision, so compute
    # the channel in float32 for fp16/bf16 inputs and cast the result back.
    orig_dtype = z.dtype
    compute_dtype = (
        torch.float32
        if orig_dtype in (torch.float16, torch.bfloat16)
        else orig_dtype
    )

    s = _to_complex(z.to(compute_dtype))
    # Average symbol power 2P  <=>  power P per real component.
    s = normalize_power(s, 2.0 * P)

    gamma = _gamma(snr_db, s)
    noise = _complex_noise(s, P, gamma, generator=generator)

    if channel_type == "Fading":
        h = _rayleigh_gain(s, generator=generator)
        # y = (h*s + n) / h, with a small guard against a deep-fade division
        # by zero.  h.abs().square().clamp_min(1e-16) == |h|^2 for normal draws.
        h_abs_sq = h.abs().square().clamp_min(1e-16)
        y = (h * s + noise) * h.conj() / h_abs_sq
        return _to_real(y).to(orig_dtype)

    return _to_real(s + noise).to(orig_dtype)
