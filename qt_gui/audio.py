"""Decode the recording and display its full-length, unstandardized Log-Mel."""
from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import soundfile as sf
from ser.features import DEFAULT_AUDIO, log_mel_frames, mel_filterbank, mono_resample

AUDIO_EXTENSIONS = (".wav", ".m4a", ".mp3", ".flac", ".ogg", ".aiff", ".aif")
AUDIO_FORMATS = "WAV, M4A, MP3, FLAC, OGG и AIFF"
AUDIO_FILTER = "Аудиофайлы (" + " ".join(f"*{ext}" for ext in AUDIO_EXTENSIONS) + ")"

SAMPLE_RATE = DEFAULT_AUDIO.sample_rate
N_FFT = DEFAULT_AUDIO.n_fft
WIN_LENGTH = DEFAULT_AUDIO.win_length
HOP_LENGTH = DEFAULT_AUDIO.hop_length
N_MELS = DEFAULT_AUDIO.n_mels
FMIN, FMAX = DEFAULT_AUDIO.fmin, DEFAULT_AUDIO.fmax
PARAMETERS = {
    "sample_rate": SAMPLE_RATE, "n_fft": N_FFT, "win_length": WIN_LENGTH,
    "hop_length": HOP_LENGTH, "n_mels": N_MELS, "fmin": FMIN, "fmax": FMAX,
    "window": "periodic_hann", "center": False, "power": 2,
    "mel_scale": "htk", "filter_norm": "slaney", "log_floor": 1e-10,
    "preview": "full_recording", "preview_window_start_s": 0,
    "standardization": "not_applied",
}


@dataclass
class AudioPreview:
    path: str
    sample_rate: int
    channels: int
    duration_s: float
    waveform: np.ndarray
    log_mel: np.ndarray
    analysis_waveform: np.ndarray
    playback_wav: bytes | None = None

    def signal_issue(self) -> str:
        # Require at least 120 ms of signal above -70 dBFS, measured in 20 ms frames.
        frame = round(SAMPLE_RATE * .020)
        usable = self.analysis_waveform.size // frame * frame
        if usable >= 6 * frame:
            blocks = self.analysis_waveform[:usable].reshape(-1, frame)
            power = np.var(blocks, axis=1, dtype=np.float64)
            if np.count_nonzero(power > 1e-7) >= 6:
                return ""
        return "Для распознавания нужна слышимая речь. Запись слишком тихая или короткая."

    def metadata(self) -> dict:
        return {
            "file": self.path, "source_sample_rate": self.sample_rate,
            "channels": self.channels, "duration_s": self.duration_s,
            "log_mel_shape": list(self.log_mel.shape), "preprocessing": PARAMETERS,
            "model_connected": False, "prediction": None,
        }


def log_mel_preview(mono: np.ndarray) -> np.ndarray:
    return log_mel_frames(mono)


def _validate_audio(duration, rate, channels):
    if not 0 < duration <= 60:
        raise ValueError("Выберите непустую запись длительностью до 60 секунд.")
    if not 1 <= channels <= 8:
        raise ValueError("Поддерживается до 8 аудиоканалов.")
    if not 8000 <= rate <= 192000:
        raise ValueError("Поддерживаемая частота аудио — от 8 до 192 кГц.")


def _m4a_command(tool, args):
    executable = shutil.which(tool)
    if not executable:
        raise ValueError("Для M4A установите FFmpeg с ffprobe и добавьте их папку в PATH.")
    try:
        return subprocess.run([executable, "-v", "error", "-protocol_whitelist", "file,pipe", *args],
                              capture_output=True, timeout=20, check=True,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    except subprocess.TimeoutExpired as error:
        raise ValueError("Истекло время чтения M4A.") from error
    except subprocess.CalledProcessError as error:
        raise ValueError("Не удалось декодировать звуковую дорожку M4A.") from error


def _read_m4a(source):
    probe = _m4a_command("ffprobe", ["-f", "mov", "-select_streams", "a:0", "-show_entries",
                         "stream=sample_rate,channels,duration:format=duration", "-of", "json", "-i", str(source)])
    try:
        info = json.loads(probe)
        stream = info["streams"][0]
        rate, channels = int(stream["sample_rate"]), int(stream["channels"])
        duration = float(stream.get("duration") or info["format"]["duration"])
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise ValueError("В M4A отсутствует читаемая звуковая дорожка.") from error
    _validate_audio(duration, rate, channels)
    data = _m4a_command("ffmpeg", ["-nostdin", "-f", "mov", "-i", str(source), "-map", "0:a:0",
                         "-t", str(duration), "-ac", "1", "-ar", str(rate), "-f", "f32le", "pipe:1"])
    return np.frombuffer(data, dtype="<f4"), rate, channels


def load_preview(path: str) -> AudioPreview:
    source = Path(path).resolve()
    if source.suffix.lower() not in AUDIO_EXTENSIONS:
        raise ValueError(f"Поддерживаемые форматы: {AUDIO_FORMATS}.")
    with source.open("rb") as stream:
        if stream.read(80).startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError("Это указатель Git LFS. Для воспроизведения нужен загруженный аудиофайл.")
    if source.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("Максимальный размер аудиофайла — 64 МБ.")
    if source.suffix.lower() == ".m4a":
        mono, rate, channels = _read_m4a(source)
    else:
        try:
            info = sf.info(str(source))
            _validate_audio(info.duration, info.samplerate, info.channels)
            samples, rate = sf.read(str(source), dtype="float32", always_2d=True)
        except sf.LibsndfileError as error:
            raise ValueError(f"Не удалось прочитать аудио: {source.name}.") from error
        channels = info.channels
        mono = samples.mean(axis=1)
    duration = len(mono) / rate
    _validate_audio(duration, rate, channels)
    if not np.isfinite(mono).all():
        raise ValueError("В аудиоданных обнаружены некорректные значения NaN или Inf.")
    analysis_waveform = mono_resample(mono, rate)
    playback_wav = None
    if source.suffix.lower() == ".m4a":
        # Play the same decoded track even when the Qt backend lacks the source codec.
        stream = BytesIO()
        sf.write(stream, mono, rate, format="WAV", subtype="PCM_16")
        playback_wav = stream.getvalue()
    return AudioPreview(str(source), rate, channels, duration, mono, log_mel_preview(analysis_waveform),
                        analysis_waveform, playback_wav)
