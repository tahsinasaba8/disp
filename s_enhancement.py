import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

# Load speech
fs, signal = wavfile.read("speech.wav")

# Mono
if len(signal.shape) > 1:
    signal = signal[:, 0]

signal = signal.astype(float)

# a) Add White Noise (SNR = 10 dB)

def add_noise(x, snr_db):
    signal_power = np.mean(x**2)
    noise_power = signal_power / (10**(snr_db/10))
    noise = np.sqrt(noise_power) * np.random.randn(len(x))
    return x + noise, noise

noisy_signal, noise = add_noise(signal, 10)


# SNR Function

def compute_snr(clean, noisy):
    noise = noisy - clean
    return 10 * np.log10(np.mean(clean**2) / np.mean(noise**2))

snr_before = compute_snr(signal, noisy_signal)


# b) Spectral Subtraction

frame_size = 256

enhanced = np.zeros_like(noisy_signal)

for i in range(0, len(noisy_signal) - frame_size, frame_size):
    frame = noisy_signal[i:i+frame_size]

    # FFT
    spectrum = np.fft.rfft(frame)
    mag = np.abs(spectrum)
    phase = np.angle(spectrum)

    # Estimate noise spectrum (simple assumption)
    noise_mag = np.mean(mag) * 0.8

    # Spectral subtraction
    clean_mag = mag - noise_mag
    clean_mag = np.maximum(clean_mag, 0)

    # Reconstruct
    clean_spec = clean_mag * np.exp(1j * phase)
    clean_frame = np.fft.irfft(clean_spec)

    enhanced[i:i+frame_size] = clean_frame


# c) SNR After Enhancement

snr_after = compute_snr(signal, enhanced)

print("SNR Before Enhancement:", snr_before)
print("SNR After Enhancement:", snr_after)
print("Improvement:", snr_after - snr_before)


# Plot signals

plt.figure()

plt.subplot(3,1,1)
plt.plot(signal)
plt.title("Original Speech")

plt.subplot(3,1,2)
plt.plot(noisy_signal)
plt.title("Noisy Speech")

plt.subplot(3,1,3)
plt.plot(enhanced)
plt.title("Enhanced Speech")

plt.tight_layout()
plt.show()