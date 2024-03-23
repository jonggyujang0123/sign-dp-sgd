import torch
import torch.nn as nn
from model.resnet import ResNet10, ResNet18, ResNet34, ResNet50, ResNet101, ResNet152
from model.resnext import ResNeXt29_2x64d, ResNeXt29_4x64d, ResNeXt29_8x64d, ResNeXt29_32x4d
from model.VGG import VGG11, VGG13, VGG16, VGG19
from model.ViT import setup_ViT

class Dense(nn.Module):
    def __init__(self, in_features, out_features, activation=None):
        super(Dense, self).__init__()
        hidden_features = in_features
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

def build_model(config):
    if config.model.name == 'dense':
        model = Dense(
                in_features = config.dataset.channels * config.dataset.img_size**2,
                out_features = config.dataset.num_classes,
                ).to(config.device)
    elif config.model.name == 'resnet10':
        model = ResNet10(
                num_channel = config.dataset.channels,
                num_classes = config.dataset.num_classes,
                input_size = config.dataset.img_size,
                ).to(config.device)
    elif config.model.name == 'resnet18':
        model = ResNet18(
                num_channel = config.dataset.channels,
                num_classes = config.dataset.num_classes,
                input_size = config.dataset.img_size,
                ).to(config.device)
    elif config.model.name == 'resnet34':
        model = ResNet34(
                num_channel = config.dataset.channels,
                num_classes = config.dataset.num_classes,
                input_size = config.dataset.img_size,
                ).to(config.device)
    elif config.model.name == 'resnet50':
        model = ResNet50(
                num_channel = config.dataset.channels,
                num_classes = config.dataset.num_classes,
                input_size = config.dataset.img_size,
                ).to(config.device)
    elif config.model.name == 'resnet101':
        model = ResNet101(
                num_channel = config.dataset.channels,
                num_classes = config.dataset.num_classes,
                input_size = config.dataset.img_size,
                ).to(config.device)
    elif config.model.name == 'resnet152':
        model = ResNet152(
                num_channel = config.dataset.channels,
                num_classes = config.dataset.num_classes,
                input_size = config.dataset.img_size,
                ).to(config.device)
    # elif config.model.name == 'resnext29_2x64d':
    #     model = ResNeXt29_2x64d(
    #             num_channel = config.dataset.channels,
    #             num_classes = config.dataset.num_classes,
    #             ).to(config.device)
    # elif config.model.name == 'resnext29_4x64d':
    #     model = ResNeXt29_4x64d(
    #             num_channel = config.dataset.channels,
    #             num_classes = config.dataset.num_classes,
    #             ).to(config.device)
    # elif config.model.name == 'resnext29_8x64d':
    #     model = ResNeXt29_8x64d(
    #             num_channel = config.dataset.channels,
    #             num_classes = config.dataset.num_classes,
    #             ).to(config.device)
    # elif config.model.name == 'resnext29_32x4d':
    #     model = ResNeXt29_32x4d(
    #             num_channel = config.dataset.channels,
    #             num_classes = config.dataset.num_classes,
    #             ).to(config.device)
    elif config.model.name == 'vgg11':
        model = VGG11(
                num_channel = config.dataset.channels,
                num_classes = config.dataset.num_classes,
                input_size = config.dataset.img_size,
                ).to(config.device)
    elif config.model.name == 'vgg13':
        model = VGG13(
                num_channel = config.dataset.channels,
                num_classes = config.dataset.num_classes,
                input_size = config.dataset.img_size,
                ).to(config.device)
    elif config.model.name == 'vgg16':
        model = VGG16(
                num_channel = config.dataset.channels,
                num_classes = config.dataset.num_classes,
                input_size = config.dataset.img_size,
                ).to(config.device)
    elif config.model.name == 'vgg19':
        model = VGG19(
                num_channel = config.dataset.channels,
                num_classes = config.dataset.num_classes,
                input_size = config.dataset.img_size,
                ).to(config.device)
    elif config.model.name == 'ViT_B_16':
        model = setup_ViT(config).to(config.device)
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
