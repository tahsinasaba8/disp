import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.io.wavfile import write


fs, signal = wavfile.read("speech.wav")

if len(signal.shape) > 1:
    signal = signal[:, 0]

signal = signal.astype(float)

frame_size = int(0.02 * fs)   # 20 ms
frame_shift = int(0.01 * fs)  # 10 ms

energy = []
zcr = []
frames = []

for i in range(0, len(signal) - frame_size, frame_shift):
    frame = signal[i:i+frame_size]
    frames.append(frame)

    # Short Time Energy
    en = np.sum(frame ** 2) / frame_size
    energy.append(en)

    # Zero Crossing Rate
    zc = np.sum(np.abs(np.diff(np.sign(frame)))) / (2 * frame_size)
    zcr.append(zc)

energy = np.array(energy)
zcr = np.array(zcr)

energy_th = np.mean(energy) * 0.5
zcr_th = np.mean(zcr)

speech_frames = []

for i in range(len(energy)):
    if energy[i] > energy_th and zcr[i] < zcr_th:
        speech_frames.append(frames[i])


speech_signal = np.hstack(speech_frames)


write("speech_segmented.wav", fs, speech_signal.astype(np.int16))

print("Speech segments saved as speech_segmented.wav")


plt.figure()

plt.plot(signal, label="Original")
plt.plot(np.arange(len(energy))*frame_shift, energy/max(energy)*np.max(signal), label="Energy (scaled)")

plt.title("VAD using Energy + ZCR")
plt.legend()
plt.show()