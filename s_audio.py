import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

fs, signal = wavfile.read("speech.wav")


print("Sampling Rate:", fs)
print("Total Samples:", len(signal))
print("Duration:", len(signal)/fs)
print("Max Amplitude:", np.max(signal))
print("Min Amplitude:", np.min(signal))


plt.plot(signal)
plt.title("Waveform")
plt.xlabel("Samples")
plt.ylabel("Amplitude")
plt.show()

# FFT
fft = np.fft.fft(signal)
magnitude = np.abs(fft)

# Plot spectrum
plt.plot(magnitude)
plt.title("Magnitude Spectrum")
plt.xlabel("Frequency")
plt.ylabel("Magnitude")
plt.show()