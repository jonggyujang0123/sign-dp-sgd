"""VGG11/13/16/19 in Pytorch."""
import torch
import torch.nn as nn
import torchvision 
cfg = {
    "VGG11": [64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
    "VGG13": [64, 64, "M", 128, 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
    "VGG16": [
        64,
        64,
        "M",
        128,
        128,
        "M",
        256,
        256,
        256,
        "M",
        512,
        512,
        512,
        "M",
        512,
        512,
        512,
        "M",
    ],
    "VGG19": [
        64,
        64,
        "M",
        128,
        128,
        "M",
        256,
        256,
        256,
        256,
        "M",
        512,
        512,
        512,
        512,
        "M",
        512,
        512,
        512,
        512,
        "M",
    ],
}


class VGG(nn.Module):
    def __init__(self, vgg_name, num_classes=10, num_channel=3, input_size=32):
        super(VGG, self).__init__()
        self.input_size = input_size
        self.input_channel = num_channel
        self.features = self._make_layers(cfg[vgg_name])
        self.classifier = nn.Linear(512, num_classes)
        # self.init_weights()
        
    def forward(self, x):
        out = self.features(x)
        out = out.view(out.size(0), -1)
        out = self.classifier(out)
        return out

    def _make_layers(self, cfg):
        layers = []
        in_channels = self.input_channel
        for x in cfg:
            if x == "M":
                layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
                self.input_size = self.input_size // 2
            else:
                layers += [
                    nn.Conv2d(in_channels, x, kernel_size=3, padding=1),
                    # nn.LayerNorm([x, self.input_size, self.input_size]) if self.layer_norm else nn.InstanceNorm2d(x),
                    nn.BatchNorm2d(x),
                    nn.ReLU(),
                ]
                in_channels = x
        layers += [nn.AvgPool2d(kernel_size=self.input_size, stride=self.input_size)]
        return nn.Sequential(*layers)
    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight.data, mode='fan_out')
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight.data, 0, 0.001)
                m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()


def replace_bn_with_gn(module, num_groups):
    """
    모듈 내의 모든 BatchNorm 레이어(BatchNorm1d, BatchNorm2d, BatchNorm3d)를
    GroupNorm 레이어로 교체하는 함수.
    """
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm1d):
            # Create a new GroupNorm layer with the same parameters
            group_norm = nn.GroupNorm(
                num_groups=num_groups,
                num_channels=child.num_features,
                eps=child.eps,
                affine=child.affine
            )
            # Copy the weights and biases from the BatchNorm1d layer to the GroupNorm layer
            if child.affine:
                group_norm.weight.data = child.weight.data.clone()
                group_norm.bias.data = child.bias.data.clone()
            group_norm.weight.requires_grad = False
            group_norm.bias.requires_grad = False
            # Replace the BatchNorm1d layer with the GroupNorm layer
            setattr(module, name, group_norm)

        elif isinstance(child, nn.BatchNorm2d):
            # Create a new GroupNorm layer with the same parameters
            group_norm = nn.GroupNorm(
                num_groups=num_groups,
                num_channels=child.num_features,
                eps=child.eps,
                affine=child.affine
            )
            # Copy the weights and biases from the BatchNorm2d layer to the GroupNorm layer
            if child.affine:
                group_norm.weight.data = child.weight.data.clone()
                group_norm.bias.data = child.bias.data.clone()
            group_norm.weight.requires_grad = False
            group_norm.bias.requires_grad = False
            # Replace the BatchNorm2d layer with the GroupNorm layer
            setattr(module, name, group_norm)

        elif isinstance(child, nn.BatchNorm3d):
            # Create a new GroupNorm layer with the same parameters
            group_norm = nn.GroupNorm(
                num_groups=num_groups,
                num_channels=child.num_features,
                eps=child.eps,
                affine=child.affine
            )
            # Copy the weights and biases from the BatchNorm3d layer to the GroupNorm layer
            if child.affine:
                group_norm.weight.data = child.weight.data.clone()
                group_norm.bias.data = child.bias.data.clone()
            group_norm.weight.requires_grad = False
            group_norm.bias.requires_grad = False
            # Replace the BatchNorm3d layer with the GroupNorm layer
            setattr(module, name, group_norm)

        else:
            # Recursively apply to child modules
            replace_bn_with_gn(child, num_groups)


def VGG19(num_classes=10, num_channel=3, input_size=32):
    model=VGG("VGG19", num_classes, num_channel, input_size)
    replace_bn_with_gn(model,32)
    return model

def VGG16(num_classes=10, num_channel=3, input_size=32):
    model=VGG("VGG16", num_classes, num_channel, input_size)
    replace_bn_with_gn(model,32)
    return model

def VGG13(num_classes=10, num_channel=3, input_size=32):
    model=VGG("VGG13", num_classes, num_channel, input_size)
    replace_bn_with_gn(model,32)
    return model

def VGG11(num_classes=10, num_channel=3, input_size=32):
    model=VGG("VGG11", num_classes, num_channel, input_size)
    replace_bn_with_gn(model,32)
    return model


def test():
    net = VGG("VGG11")
    x = torch.randn(2, 3, 32, 32)
    y = net(x)
    print(y.size())


# test()
