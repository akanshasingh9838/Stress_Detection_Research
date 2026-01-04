import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os

print('cuda_available:', torch.cuda.is_available())
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Using device:', device)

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

class DummyDataset(Dataset):
    def __init__(self, n):
        self.n = n
    def __len__(self):
        return self.n
    def __getitem__(self, idx):
        # mel: (64,160)
        mel = np.random.randn(64,160).astype(np.float32)
        mel = torch.from_numpy(mel).unsqueeze(0)  # (1,64,160)
        label = torch.tensor(np.random.randint(0,2), dtype=torch.long)
        return mel, label


def train_model(train_ds, test_ds, epochs=1, batch_size=8, device=None):
    device = device if device is not None else (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
    num_workers = 0 if os.name == 'nt' else 2
    pin = True if device.type == 'cuda' else False
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)

    model = StressCNN().to(device)
    print('Model params device:', next(model.parameters()).device)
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
        acc = correct / total if total>0 else 0.0
        print(f'Epoch {epoch+1}/{epochs} val_acc={acc:.4f}')
        best_acc = max(best_acc, acc)

    return best_acc

if __name__ == '__main__':
    train_ds = DummyDataset(32)
    test_ds = DummyDataset(16)
    acc = train_model(train_ds, test_ds, epochs=1, batch_size=8, device=device)
    print('Smoke run best acc:', acc)
