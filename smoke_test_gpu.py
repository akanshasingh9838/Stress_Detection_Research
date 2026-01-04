import torch
import torch.nn as nn

print("cuda_available:", torch.cuda.is_available())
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

model = StressCNN().to(device)
print('Model device:', next(model.parameters()).device)

# Dummy batch
x = torch.randn(2, 1, 64, 160, dtype=torch.float32).to(device)
with torch.no_grad():
    out = model(x)

print('Output shape:', out.shape)
print('Done')
