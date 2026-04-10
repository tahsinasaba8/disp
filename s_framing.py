import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

# Load audio
fs, signal = wavfile.read("speech.wav")

# If stereo → mono
if len(signal.shape) > 1:
    signal = signal[:, 0]

# Convert to float
signal = signal.astype(float)

# Frame parameters
frame_size = int(0.025 * fs)   
frame_shift = int(0.01 * fs)   

# Framing
frames = []
for i in range(0, len(signal) - frame_size, frame_shift):
    frames.append(signal[i:i+frame_size])

frames = np.array(frames)

print("Total Frames:", len(frames))

# Hamming window
hamming = np.hamming(frame_size)

# window
windowed_frames = frames * hamming

# Plot first frame (before & after)
plt.figure()

plt.subplot(2,1,1)
plt.plot(frames[0])
plt.title("Before Window")

plt.subplot(2,1,2)
plt.plot(windowed_frames[0])
plt.title("After Hamming Window")

plt.tight_layout()
plt.show()