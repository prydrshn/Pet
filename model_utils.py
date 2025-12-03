# model_utils.py
import os
from typing import Tuple, List
import numpy as np
import librosa
import joblib

# ====== CONFIG (adjust if your training differed) ======
MODEL_PATH = "model.joblib"
TARGET_SR = 48000          # RAVDESS native SR; change to 22050/16000 if you trained that way
N_MFCC = 40
N_FFT = 2048
HOP_LENGTH = 512
WINDOW_SECONDS = 3.0       # fixed window length to standardize features
VAD_TOP_DB = 30            # silence threshold for librosa.effects.split
MIN_VOICE_MS = 60          # minimum voiced chunk to keep (in ms)
TARGET_RMS_DBFS = -20.0    # loudness normalization target (approx)
# =======================================================

_model = None

def load_model(path: str = MODEL_PATH):
    """Load the fitted sklearn Pipeline (Scaler + RF) once."""
    global _model
    if _model is None:
        _model = joblib.load(path)
    return _model

def _loudness_normalize(y: np.ndarray, target_dbfs: float = TARGET_RMS_DBFS) -> np.ndarray:
    """
    Simple per-file loudness normalization based on RMS.
    Scales signal so that 20*log10(rms) ~= target_dbfs.
    """
    eps = 1e-9
    rms = np.sqrt(np.mean(y**2) + eps)
    if rms < eps:
        return y
    current_db = 20.0 * np.log10(rms + eps)
    gain_db = target_dbfs - current_db
    gain = 10.0 ** (gain_db / 20.0)
    return y * gain

def _trim_silence_vad(y: np.ndarray, sr: int) -> np.ndarray:
    """
    Energy-based VAD using librosa.effects.split to remove long silences/noise-only regions.
    Keeps only segments above VAD_TOP_DB and longer than MIN_VOICE_MS.
    """
    intervals = librosa.effects.split(y, top_db=VAD_TOP_DB)
    if len(intervals) == 0:
        return y  # nothing detected; return original
    min_len = int((MIN_VOICE_MS / 1000.0) * sr)
    chunks = []
    for start, end in intervals:
        if end - start >= min_len:
            chunks.append(y[start:end])
    if len(chunks) == 0:
        return y
    return np.concatenate(chunks)

def _pad_or_crop(y: np.ndarray, sr: int, seconds: float) -> np.ndarray:
    """Pad with zeros or crop to exactly `seconds` length for consistent MFCC statistics."""
    target_len = int(seconds * sr)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)), mode='constant')
    else:
        y = y[:target_len]
    return y

def extract_mean_mfcc(filepath: str) -> np.ndarray:
    """
    Full, training-matched preprocessing:
      1) Load at native SR, mono
      2) Resample to TARGET_SR
      3) Trim leading/trailing silence AND apply simple VAD
      4) Per-file loudness normalization to TARGET_RMS_DBFS
      5) Pad/crop to fixed WINDOW_SECONDS
      6) Compute MFCCs (N_MFCC) and take mean over time -> shape (1, N_MFCC)
    """
    # 1) load (keep original sr, mono)
    y, sr = librosa.load(filepath, sr=None, mono=True)
    # quick trim edges
    y, _ = librosa.effects.trim(y, top_db=30)

    # 2) resample to match training SR
    if sr != TARGET_SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)
        sr = TARGET_SR

    # 3) VAD (remove silent segments)
    y = _trim_silence_vad(y, sr)

    # safety: if all-silence after VAD, fall back to small noise to avoid NaNs
    if not np.any(np.abs(y) > 0):
        y = np.zeros(int(WINDOW_SECONDS * sr), dtype=np.float32)

    # 4) loudness normalization
    y = _loudness_normalize(y)

    # 5) fixed window
    y = _pad_or_crop(y, sr, WINDOW_SECONDS)

    # 6) MFCC mean
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH)
    mfcc_mean = np.mean(mfcc, axis=1).astype(np.float32)   # (N_MFCC,)
    return mfcc_mean.reshape(1, -1)

def predict_from_file(filepath: str) -> Tuple[str, float]:
    """
    Returns (top_label, top_confidence)
    """
    model = load_model()
    feat = extract_mean_mfcc(filepath)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(feat)[0]
        idx = int(np.argmax(probs))
        return str(model.classes_[idx]), float(probs[idx])
    else:
        return str(model.predict(feat)[0]), 1.0

def topk_from_file(filepath: str, k: int = 3) -> List[Tuple[str, float]]:
    """
    Returns top-k (label, probability) for UI display.
    """
    model = load_model()
    feat = extract_mean_mfcc(filepath)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(feat)[0]
        idx = np.argsort(probs)[::-1][:k]
        return [(str(model.classes_[i]), float(probs[i])) for i in idx]
    else:
        label = model.predict(feat)[0]
        return [(str(label), 1.0)]
