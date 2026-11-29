import torch
import torch.nn as nn
from torchvision import models

class NoduleClassifier2_5D(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.network = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.network.fc = nn.Linear(self.network.fc.in_features, num_classes)
    def forward(self, x):
        return self.network(x)