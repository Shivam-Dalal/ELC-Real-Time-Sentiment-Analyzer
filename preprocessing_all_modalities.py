"""
Module 2: compact preprocessing demonstrations for all four modalities.
These examples demonstrate operations; the primary trained model uses text.
"""
import re
import numpy as np
from PIL import Image, ImageFilter
from scipy.signal import butter, sosfiltfilt
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# 1) TEXT: lowercase/cleaning + stopword removal
def preprocess_text(text):
    text = re.sub(r"[^a-zA-Z0-9\\s']", " ", str(text).lower())
    tokens = [w for w in text.split() if w not in ENGLISH_STOP_WORDS]
    return tokens

# 2) IMAGE: resize + grayscale + median denoising
def preprocess_image(path, size=(128,128)):
    image = Image.open(path).convert("RGB").resize(size)
    gray = image.convert("L")
    denoised = gray.filter(ImageFilter.MedianFilter(size=3))
    arr = np.asarray(denoised, dtype=np.float32) / 255.0  # normalization
    return arr

# 3) AUDIO: mono conversion/resampling is shown by averaging channels and
#    a Butterworth band-pass filter reduces out-of-band noise.
def preprocess_audio(samples, sample_rate, low_hz=80, high_hz=4000):
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)  # stereo -> mono
    nyquist = sample_rate / 2
    high = min(high_hz, nyquist*0.95)
    low = min(low_hz, high*0.5)
    sos = butter(4, [low/nyquist, high/nyquist], btype="bandpass", output="sos")
    return sosfiltfilt(sos, x)

# 4) EEG/ECG: band-pass filtering + moving-average smoothing
def preprocess_signal(signal, sample_rate, low_hz=0.5, high_hz=40, window=5):
    x = np.asarray(signal, dtype=np.float32)
    nyquist = sample_rate/2
    high = min(high_hz, nyquist*0.95)
    low = max(0.05, min(low_hz, high*0.5))
    sos = butter(3, [low/nyquist, high/nyquist], btype="bandpass", output="sos")
    filtered = sosfiltfilt(sos, x)
    kernel = np.ones(window, dtype=np.float32)/window
    smoothed = np.convolve(filtered, kernel, mode="same")
    return smoothed
