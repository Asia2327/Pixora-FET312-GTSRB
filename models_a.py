import torch
import torch.nn as nn

class SmallCNN(nn.Module):
    def __init__(self, num_classes=43, dropout=0.3, channels=(32, 64, 128)):
        super().__init__()
        layers, c_in = [], 3
        for c in channels:
            layers += [nn.Conv2d(c_in, c, kernel_size=3, padding=1),
                       nn.BatchNorm2d(c), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(c_in, num_classes)

    def forward(self, x):
        x = torch.flatten(self.pool(self.features(x)), 1)
        return self.fc(self.drop(x))

def param_table(model, input_size=(1, 3, 64, 64)):
    rows, x = [("Input", tuple(input_size[1:]), 0)], torch.zeros(input_size)
    model.eval()
    with torch.no_grad():
        for layer in list(model.features) + [model.pool, nn.Flatten(), model.drop, model.fc]:
            x = layer(x)
            rows.append((repr(layer) if isinstance(layer, (nn.Conv2d, nn.Linear)) else layer.__class__.__name__,
                         tuple(x.shape[1:]), sum(p.numel() for p in layer.parameters())))
    return rows
