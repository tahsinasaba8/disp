import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

# Load audio
fs, signal = wavfile.read("speech.wav")

# Mono
if len(signal.shape) > 1:
    signal = signal[:, 0]

signal = signal.astype(float)

# Frame parameters
frame_size = int(0.03 * fs)   # 30 ms
frame_shift = int(0.01 * fs)  # 10 ms

energy_threshold = 0.01

pitch = []
time_axis = []

# Framing loop
for i in range(0, len(signal) - frame_size, frame_shift):
    frame = signal[i:i+frame_size]

    # Energy (voiced/unvoiced detection)
    energy = np.sum(frame**2) / frame_size

    if energy < energy_threshold:
        pitch.append(0)   # unvoiced
    else:
        # Autocorrelation
        corr = np.correlate(frame, frame, mode='full')
        corr = corr[len(corr)//2:]   

        # Ignore lag 0
        corr[0] = 0

        # Find peak
        peak = np.argmax(corr)

        # Convert to pitch (Hz)
        if peak != 0:
            f0 = fs / peak
        else:
            f0 = 0

        pitch.append(f0)

    time_axis.append(i / fs)

# Convert to array
pitch = np.array(pitch)

# Plot pitch contour
plt.plot(time_axis, pitch)
plt.title("Pitch Contour (F0 vs Time)")
plt.xlabel("Time (sec)")
plt.ylabel("Pitch (Hz)")
plt.grid()
plt.show()