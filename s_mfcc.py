import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.fftpack import dct

# Load audio
fs, signal = wavfile.read("speech.wav")

# Mono
if len(signal.shape) > 1:
    signal = signal[:, 0]

signal = signal.astype(float)

# 1. Pre-emphasis
pre_emphasis = 0.97
signal = np.append(signal[0], signal[1:] - pre_emphasis * signal[:-1])

# 2. Framing
frame_size = int(0.025 * fs)
frame_shift = int(0.01 * fs)

frames = []
for i in range(0, len(signal) - frame_size, frame_shift):
    frames.append(signal[i:i+frame_size])

frames = np.array(frames)

# 3. Window (Hamming)
frames = frames * np.hamming(frame_size)

# 4. FFT + Power Spectrum
NFFT = 512
fft = np.fft.rfft(frames, NFFT)
power = (1.0 / NFFT) * (np.abs(fft) ** 2)

# 5. Mel Filterbank
nfilt = 26

def hz_to_mel(hz):
    return 2595 * np.log10(1 + hz / 700)

def mel_to_hz(mel):
    return 700 * (10**(mel/2595) - 1)

low_mel = hz_to_mel(0)
high_mel = hz_to_mel(fs/2)

mel_points = np.linspace(low_mel, high_mel, nfilt+2)
hz_points = mel_to_hz(mel_points)

bins = np.floor((NFFT+1) * hz_points / fs).astype(int)

fbank = np.zeros((nfilt, int(NFFT/2 + 1)))

for j in range(1, nfilt+1):
    for i in range(bins[j-1], bins[j]):
        fbank[j-1, i] = (i - bins[j-1]) / (bins[j] - bins[j-1])
    for i in range(bins[j], bins[j+1]):
        fbank[j-1, i] = (bins[j+1] - i) / (bins[j+1] - bins[j])

filter_banks = np.dot(power, fbank.T)

# 6. Log
filter_banks = np.log(filter_banks + 1e-6)

# 7. DCT → MFCC (13 coeffs)
mfcc = dct(filter_banks, type=2, axis=1, norm='ortho')[:, :13]

# Plot MFCC heatmap
plt.imshow(mfcc.T, aspect='auto', origin='lower')
plt.title("MFCC Heatmap")
plt.xlabel("Frames")
plt.ylabel("MFCC Coefficients")
plt.colorbar()
plt.show()