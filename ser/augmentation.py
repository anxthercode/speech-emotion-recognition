"""Independent synthetic noise for training and validation, before feature extraction."""
import numpy as np
from scipy.fft import irfft, rfft

from .noise import mix_at_snr, stable_seed


def _mix(waveform, file_id, kind, snr_db, seed, subset):
    rng = np.random.default_rng(stable_seed(file_id, f"{subset}/{kind}", seed))
    noise = rng.standard_normal(len(waveform))
    if kind == "pink":
        # Amplitude ~ 1/sqrt(f), power ~ 1/f; suppress the DC component.
        spectrum = rfft(noise)
        spectrum[0] = 0
        spectrum[1:] /= np.sqrt(np.arange(1, len(spectrum)))
        noise = irfft(spectrum, n=len(waveform))
    elif kind != "white":
        raise ValueError(f"Unknown augmentation noise: {kind}")
    return mix_at_snr(waveform, noise, snr_db)[0]


def training_waveform(waveform, file_id, kind, snr_db, seed):
    return _mix(waveform, file_id, kind, snr_db, seed, "train")


def validation_waveform(waveform, file_id, kind):
    return _mix(waveform, file_id, kind, 0, 17, "validation")
