"""A temporal convolutional classifier. Each filter looks across nearby frames."""
import torch
from torch import nn


class EmotionCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList()
        channels = 25
        for out in [32, 48, 48]:
            self.blocks.append(nn.Sequential(
                nn.Conv1d(channels, out, 5, padding=2),
                nn.BatchNorm1d(out), nn.ReLU(), nn.MaxPool1d(2), nn.Dropout1d(.15)))
            channels = out
        self.classifier = nn.Sequential(nn.Dropout(.25), nn.Linear(channels*2, 3))

    def forward(self, x):
        for layer in self.blocks:
            x = layer(x)
        pooled = torch.cat([x.mean(2), x.std(2, correction=0)], dim=1)
        return self.classifier(pooled)

    def export(self):
        """Combine convolution and batch normalization for offline inference."""
        self.eval()
        layers = [torch.nn.utils.fusion.fuse_conv_bn_eval(b[0], b[1]) for b in self.blocks]
        layers.append(self.classifier[1])
        return [dict(w=layer.weight.detach().tolist(), b=layer.bias.detach().tolist())
                for layer in layers]
