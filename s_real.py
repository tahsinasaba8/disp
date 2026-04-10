import os
import numpy as np
import librosa
import sounddevice as sd
sr = 16000        
duration = 2      
n_mfcc = 13      
template_path = r"D:\3-2\disp\commands"
commands = ["stop", "go"]
templates = {}
for cmd in commands:
    cmd_folder = os.path.join(template_path, cmd)
    cmd_files = [f for f in os.listdir(cmd_folder) if f.endswith(".wav")]
    template_mfcc = []
    for f in cmd_files[:2]:  
        y, _ = librosa.load(os.path.join(cmd_folder, f), sr=sr)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        mfcc_mean = np.mean(mfcc, axis=1)
        template_mfcc.append(mfcc_mean)
    templates[cmd] = template_mfcc
print("Templates loaded for commands:", list(templates.keys()))
print("\nRecording 2 seconds audio. Speak NOW!")
y_record = sd.rec(int(duration*sr), samplerate=sr, channels=1)
sd.wait()
y_record = y_record.flatten()
mfcc_record = librosa.feature.mfcc(y=y_record, sr=sr, n_mfcc=n_mfcc)
mfcc_mean = np.mean(mfcc_record, axis=1)
min_dist = float('inf')
predicted_cmd = None
for cmd, mfcc_list in templates.items():
    for t in mfcc_list:
        dist = np.linalg.norm(mfcc_mean - t)  
        if dist < min_dist:
            min_dist = dist
            predicted_cmd = cmd
print("\nPredicted Command:", predicted_cmd)
print("\nLimitation: Accuracy depends on noise, speaker voice, and template quality.")