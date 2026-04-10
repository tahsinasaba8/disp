import os
import numpy as np
import librosa
from scipy.spatial.distance import cdist
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
TRAIN_PATH = "dataset/train"
TEST_PATH = "dataset/test"
WORDS = ["yes", "no", "up", "down"]
TRAIN_PER_WORD = 15   
TEST_PER_WORD = 10    
# MFCC Extraction
def extract_mfcc(file):
    y, sr = librosa.load(file, sr=16000)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    return mfcc.T
# DTW Distance
def dtw_distance(x, y):
    D = cdist(x, y)
    cost = np.zeros(D.shape)
    cost[0, 0] = D[0, 0]

    for i in range(1, D.shape[0]):
        cost[i, 0] = D[i, 0] + cost[i-1, 0]

    for j in range(1, D.shape[1]):
        cost[0, j] = D[0, j] + cost[0, j-1]

    for i in range(1, D.shape[0]):
        for j in range(1, D.shape[1]):
            cost[i, j] = D[i, j] + min(
                cost[i-1, j],
                cost[i, j-1],
                cost[i-1, j-1]
            )

    return cost[-1, -1]
# Prepare Dataset
train_data = []
train_labels = []
test_data = []
test_labels = []
for word in WORDS:
    # --- Train ---
    train_folder = os.path.join(TRAIN_PATH, word)
    train_files = os.listdir(train_folder)[:TRAIN_PER_WORD]
    np.random.shuffle(train_files)
    for file in train_files:
        path = os.path.join(train_folder, file)
        mfcc = extract_mfcc(path)
        train_data.append(mfcc)
        train_labels.append(word)
    # --- Test ---
    test_folder = os.path.join(TEST_PATH, word)
    test_files = os.listdir(test_folder)[:TEST_PER_WORD]
    np.random.shuffle(test_files)
    for file in test_files:
        path = os.path.join(test_folder, file)
        mfcc = extract_mfcc(path)
        test_data.append(mfcc)
        test_labels.append(word)
print("Total Train Samples:", len(train_data))
print("Total Test Samples:", len(test_data))
# Prediction (DTW)
predictions = []
for idx, test_sample in enumerate(test_data):
    distances = [
        dtw_distance(test_sample, train_sample)
        for train_sample in train_data
    ]
    predicted_label = train_labels[np.argmin(distances)]
    predictions.append(predicted_label)
    print(f"Processed Test Sample {idx+1}/{len(test_data)}")
accuracy = accuracy_score(test_labels, predictions)
print("\nFinal Accuracy:", accuracy)

cm = confusion_matrix(test_labels, predictions, labels=WORDS)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d",
            xticklabels=WORDS,
            yticklabels=WORDS)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix (DTW Word Recognition)")
plt.show()
