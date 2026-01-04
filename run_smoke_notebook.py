import os
import librosa
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import torch.nn as nn
import torch.optim as optim

print('Starting smoke run (1 epoch)')

# Dataset loading functions (same logic as notebook)
STRESS_EMOTIONS = ["angry", "fearful", "sad"]
def emotion_to_stress(emotion):
    return 1 if emotion in STRESS_EMOTIONS else 0

def load_ravdess(root_dir):
    data = []
    emotion_map = {
        "01": "neutral",
        "02": "calm",
        "03": "happy",
        "04": "sad",
        "05": "angry",
        "06": "fearful"
    }
    for r, _, files in os.walk(root_dir):
        for file in files:
            if file.endswith('.wav'):
                parts = file.split('-')
                if len(parts) > 2:
                    emotion = emotion_map.get(parts[2])
                    if emotion is None:
                        continue
                    data.append({
                        'path': os.path.join(r, file),
                        'label': emotion_to_stress(emotion),
                        'domain': 0
                    })
    return pd.DataFrame(data)

def load_iemocap(root_dir):
    data = []
    valid_emotions = {
        'ang':'angry', 'sad':'sad', 'fea':'fearful', 'neu':'neutral', 'hap':'happy'
    }
    for file in os.listdir(root_dir):
        if file.endswith('.wav'):
            parts = file.split('_')
            if len(parts) >= 2:
                code = parts[-2].lower()
                emotion = valid_emotions.get(code)
                if emotion is None:
                    continue
                data.append({
                    'path': os.path.join(root_dir, file),
                    'label': emotion_to_stress(emotion),
                    'domain': 1
                })
    return pd.DataFrame(data)

# Feature extraction
def extract_mel(path, sr=16000, max_frames=160):
    y, sr = librosa.load(path, sr=sr)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64, hop_length=160)
    mel = librosa.power_to_db(mel, ref=np.max)
    if mel.shape[1] < max_frames:
        pad_width = max_frames - mel.shape[1]
        mel = np.pad(mel, ((0,0),(0,pad_width)), mode='constant')
    else:
        mel = mel[:, :max_frames]
    return mel

class StressDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = row['path']
        mel = extract_mel(path)
        mel = np.asarray(mel, dtype=np.float32)
        mel = torch.from_numpy(mel).unsqueeze(0)
        label = int(row['label'])
        label = torch.tensor(label, dtype=torch.long)
        if self.transform is not None:
            mel = self.transform(mel)
        return mel, label

class StressCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1))
        )
        self.fc = nn.Linear(32, 2)
    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

# train function (1 epoch smoke)
def train_model(train_ds, test_ds, epochs=1, batch_size=16, device=None):
    device = device if device is not None else (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
    num_workers = 0 if os.name == 'nt' else 2
    pin = True if device.type == 'cuda' else False
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)

    print('Device in train_model:', device)
    model = StressCNN().to(device)
    print('Model device:', next(model.parameters()).device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    best_acc = 0.0
    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x = x.float().to(device)
            y = y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            optimizer.step()
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in test_loader:
                x = x.float().to(device)
                y = y.to(device)
                preds = model(x).argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
        acc = correct / total if total > 0 else 0.0
        print(f'Epoch {epoch+1}/{epochs} val_acc={acc:.4f}')
        best_acc = max(best_acc, acc)
    return best_acc

if __name__ == '__main__':
    ravdess_path = 'RAVDEES'
    iemocap_path = 'IEMOCAP/AudioWAV'

    rav_df = load_ravdess(ravdess_path)
    iem_df = load_iemocap(iemocap_path)
    print('RAVDESS rows:', len(rav_df))
    print('IEMOCAP rows:', len(iem_df))

    combined_df = pd.concat([rav_df, iem_df], ignore_index=True)
    exists_mask = combined_df['path'].apply(lambda p: os.path.exists(p))
    if not exists_mask.all():
        missing = (~exists_mask).sum()
        print(f'Warning: {missing} files missing and will be dropped')
        combined_df = combined_df[exists_mask].reset_index(drop=True)
    print('Combined rows (after filtering):', len(combined_df))

    if len(combined_df) == 0:
        print('No files found; aborting smoke run')
        exit(1)

    # balanced sample up to max_total
    max_total = 200
    samples = []
    for label in combined_df['label'].unique():
        lbl_df = combined_df[combined_df['label'] == label]
        n = min(len(lbl_df), max_total // len(combined_df['label'].unique()))
        samples.append(lbl_df.sample(n=n, random_state=42) if len(lbl_df)>n else lbl_df)
    sample_df = pd.concat(samples).reset_index(drop=True)
    print('Sampled rows for smoke run:', len(sample_df))

    train_df, test_df = train_test_split(sample_df, test_size=0.2, random_state=42, stratify=sample_df['label'])
    print('Train rows:', len(train_df), 'Test rows:', len(test_df))

    train_ds = StressDataset(train_df)
    test_ds = StressDataset(test_df)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    acc = train_model(train_ds, test_ds, epochs=1, batch_size=16, device=device)
    print('Smoke run accuracy:', acc)
