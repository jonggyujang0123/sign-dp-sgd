import torch
import torch.nn as nn


class Dense(nn.Module):
    def __init__(self, in_features, out_features, activation=None):
        super(Dense, self).__init__()
        hidden_features = 1024
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, hidden_features),
            nn.ReLU(),
            nn.Linear(hidden_features, hidden_features),
            nn.ReLU(),
            nn.Linear(hidden_features, hidden_features),
            nn.ReLU(),
            nn.Linear(hidden_features, out_features)
            )

    def forward(self, x):
        x = self.model(x)
        return x

class CNN(nn.Module):
    def __init__(self, in_channels= 1):
        super(CNN, self).__init__()
        self.conv = nn.Conv2d(in_channels, 16, 3, 2, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.relu(x)
        return x

def build_model(config):
    if config.model.name == 'dense':
        model = Dense(
                in_features = config.dataset.channels * config.dataset.img_size**2,
                out_features = config.dataset.num_classes,
                ).to(config.device)
    elif config.model.name == 'cnn':
        model = CNN(
                in_channels = config.dataset.channels,
                )
    else:
        raise ValueError('Unknown model')
    return model

if __name__=='__main__':
    from main import argparser
    import yaml
    from easydict import EasyDict as edict
    args = argparser()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    config = edict(config)
    model = build_model(config)
