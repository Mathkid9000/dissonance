import numpy as np
import librosa
import math

AIFF_FILE_PATH = './samples/Yamaha-TG77-Ivory-Piano-C4.wav'
N_FFT = 16384*2

def load_aiff():
    y, sr = librosa.load(AIFF_FILE_PATH, sr=None)
    stft_matrix = librosa.stft(y, n_fft=N_FFT, hop_length=512)
    frequencies = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)

    rms = librosa.feature.rms(y=y)[0]

    magnitudes = np.abs(stft_matrix) # (freqs, t)
    magnitudes_db = librosa.amplitude_to_db(magnitudes, ref=np.max)

    frame = magnitudes_db[:,rms.argmax() + 100].flatten()
    min_mag, max_mag = min(frame), max(frame)
    frame = (frame - min_mag) / (max_mag - min_mag)

    return frequencies[:4096:2], frame[:4096:2]

def calculate_dissonance(*tones): # freqs1, mags1, freqs2, mags2, ...
    # same partials as the audio: 20 strongest peaks, 80 dB scale -> linear amplitude
    def partials(freqs, mags):
        peaks = np.flatnonzero((mags[1:-1] > mags[:-2]) & (mags[1:-1] >= mags[2:])) + 1
        peaks = peaks[np.argsort(mags[peaks])[-20:]]
        peaks = peaks[mags[peaks] > 0.675]
        return freqs[peaks], 10 ** ((mags[peaks] - 1) * 80 / 20)

    f, a = np.concatenate([partials(f, m) for f, m in zip(tones[::2], tones[1::2], strict=True)], axis=1)
    i, j = np.triu_indices(len(f), k=1) # every pair of partials once

    # Plomp-Levelt curve with Sethares' constants
    s = 0.24 / (0.0207 * np.minimum(f[i], f[j]) + 18.96)
    x = s * np.abs(f[i] - f[j])
    return float(np.sum(np.minimum(a[i], a[j]) * 5 * (np.exp(-3.51 * x) - np.exp(-5.75 * x))))

def calculate_distance(notes):
    gaps = [ abs(a - b) for a, b in zip(notes[:-1], notes[1:]) ]

    gaps = [ math.sqrt(min(g, 12 / 3)) for g in gaps ]

    return sum(gaps) / len(gaps)