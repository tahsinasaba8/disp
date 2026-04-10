import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

# Load audio
fs, signal = wavfile.read("speech.wav")

# Convert to mono if needed
if len(signal.shape) > 1:
    signal = signal[:, 0]

signal = signal.astype(float)

# Frame parameters
frame_size = int(0.025 * fs)   # 25 ms
frame_shift = int(0.01 * fs)   # 10 ms

# Hamming window
window = np.hamming(frame_size)

# STFT
frames = []
for i in range(0, len(signal) - frame_size, frame_shift):
    frame = signal[i:i+frame_size]
    frame = frame * window
    fft = np.fft.rfft(frame)          # rfft
    frames.append(np.abs(fft))        # magnitude

frames = np.array(frames)

# Convert to dB
spectrogram = 20 * np.log10(frames + 1e-6)

# Plot spectrogram
plt.imshow(spectrogram.T, aspect='auto', origin='lower')
plt.title("Spectrogram")
plt.xlabel("Frames")
plt.ylabel("Frequency Bins")
plt.colorbar(label="dB")
plt.show()