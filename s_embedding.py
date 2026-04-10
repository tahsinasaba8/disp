import numpy as np
import os
import librosa
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

base_path = r"D:\3-2\disp\speaker dataset"

# get speaker folders
speakers = os.listdir(base_path)

X = []
y = []

def extract_features(file):
    audio, sr = librosa.load(file, sr=16000)

    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    delta = librosa.feature.delta(mfcc)

    feat = np.concatenate((
        np.mean(mfcc, axis=1),
        np.mean(delta, axis=1)
    ))

    return feat


for spk in speakers:
    folder = os.path.join(base_path, spk)

    if not os.path.isdir(folder):
        continue

    files = os.listdir(folder)

    for f in files:
        if f.endswith(".wav"):
            path = os.path.join(folder, f)

            try:
                X.append(extract_features(path))
                y.append(spk)
            except:
                pass

X = np.array(X)
y = np.array(y)

print("Total samples:", len(X))



X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)


model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)


print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))