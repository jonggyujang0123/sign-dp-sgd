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
        # if num_channel == 1:
            # self.layer_norm = True
        # else:
        self.layer_norm = True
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
                    nn.LayerNorm([x, self.input_size, self.input_size]) if self.layer_norm else nn.InstanceNorm2d(x),
                    #  nn.BatchNorm2d(x),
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



def replace_bn_with_in(module):
    """
    모듈 내의 모든 BatchNorm 레이어(BatchNorm1d, BatchNorm2d, BatchNorm3d)를
    해당하는 InstanceNorm 레이어로 교체하는 함수.
    """
    # 모듈을 순회하며 서브모듈을 찾는다.
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm1d):
            setattr(module, name, nn.InstanceNorm1d(child.num_features, affine=True))
        elif isinstance(child, nn.BatchNorm2d):
            setattr(module, name, nn.InstanceNorm2d(child.num_features, affine=True))
        elif isinstance(child, nn.BatchNorm3d):
            setattr(module, name, nn.InstanceNorm3d(child.num_features, affine=True))
        elif isinstance(child, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            setattr(module, name, nn.Identity())
        else:
            # 서브모듈이 BatchNorm이 아니라면, 그 서브모듈 내에서 재귀적으로 탐색을 계속한다.
            replace_bn_with_in(child)


def VGG19(num_classes=10, num_channel=3, input_size=32):
    if input_size == 32:
        return VGG("VGG19", num_classes, num_channel, input_size)
    else:
        model = torchvision.models.vgg19(weights='IMAGENET1K_V1')
        if num_channel == 1:
            model.features[0] = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        replace_bn_with_in(model)
        model.classifier[6] = nn.Linear(4096, num_classes)
        return model 
    return VGG("VGG19", num_classes, num_channel, input_size)

def VGG16(num_classes=10, num_channel=3, input_size=32):
    if input_size == 32:
        return VGG("VGG16", num_classes, num_channel, input_size)
    else:
        model = torchvision.models.vgg16(weights='IMAGENET1K_V1')
        if num_channel == 1:
            model.features[0] = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        replace_bn_with_in(model)
        model.classifier[6] = nn.Linear(4096, num_classes)
        return model 
    # return VGG("VGG16", num_classes, num_channel, input_size)

def VGG13(num_classes=10, num_channel=3, input_size=32):
    if input_size == 32:
        return VGG("VGG13", num_classes, num_channel, input_size)
    else:
        model = torchvision.models.vgg13(weights='IMAGENET1K_V1')
        if num_channel == 1:
            model.features[0] = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        replace_bn_with_in(model)
        model.classifier[6] = nn.Linear(4096, num_classes)
        return model 
    # return VGG("VGG13", num_classes, num_channel, input_size)

def VGG11(num_classes=10, num_channel=3, input_size=32):
    if input_size == 32:
        return VGG("VGG11", num_classes, num_channel, input_size)
    else:
        model = torchvision.models.vgg11(weights='IMAGENET1K_V1')
        if num_channel == 1:
            model.features[0] = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        replace_bn_with_in(model)
        model.classifier[6] = nn.Linear(4096, num_classes)
        return model 
    # return VGG("VGG11", num_classes, num_channel, input_size)


def test():
    net = VGG("VGG11")
    x = torch.randn(2, 3, 32, 32)
    y = net(x)
    print(y.size())


# test()
