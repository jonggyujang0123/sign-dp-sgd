import torch
import torch.nn as nn
from torch.hub import load_state_dict_from_url
import torch.nn.functional as F
#  from backpack.custom_module.branching import Parallel, SumModule
import torchvision
__all__ = ['ResNet', 'resnet10', 'resnet18', 'resnet34', 'resnet50', 'resnet101']


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, input_size=32, layer_norm=True):
        super(BasicBlock, self).__init__()



        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=1, padding=1, bias=False)
        
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1, input_size=32):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, self.expansion *
                               planes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.expansion*planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10, num_channel=3, input_size=32):
        super(ResNet, self).__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(num_channel, 64, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1, input_size=input_size)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2, input_size=input_size//2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2, input_size=input_size//4)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2, input_size=input_size//8)
        self.linear = nn.Linear(512*block.expansion * int(input_size / 32)**2, num_classes)
        
        
        self.avg_pool = nn.AvgPool2d(4,4)

    def _make_layer(self, block, planes, num_blocks, stride, input_size):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride, input_size))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        #  out = F.relu(self.conv1(x))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avg_pool(out)
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out


def replace_bn_with_gn(module, num_groups, grad=True):
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            if grad:
                # Create a new GroupNorm layer with the same parameters
                norm = nn.GroupNorm(
                    num_groups=num_groups,
                    num_channels=child.num_features,
                    eps=child.eps,
                    affine=child.affine
                )
                # Copy the weights and biases from the BatchNorm2d layer to the GroupNorm layer
                norm.weight.data = child.weight.data.clone()
                norm.bias.data = child.bias.data.clone()
                norm.weight.requires_grad = grad
                norm.bias.requires_grad = grad
            # Replace the BatchNorm2d layer with the GroupNorm layer
            else:
                norm = nn.Identity()
            setattr(module, name, norm)

        else:
            # Recursively apply to child modules
            replace_bn_with_gn(child, num_groups, grad)

def ResNet10(num_classes=10, num_channel=3, input_size=32):
    if input_size == 32:
        model =ResNet(BasicBlock, [1, 1, 1, 1], num_classes=num_classes, num_channel=num_channel, input_size=input_size)
        replace_bn_with_gn(model, 64, True)
        return model
    else:
        raise NotImplementedError

def ResNet18(num_classes=10, num_channel=3, input_size=32):
    if input_size == 32:
        model = ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes, num_channel=num_channel, input_size=input_size)
        replace_bn_with_gn(model, 64, True)
        return model
    else:
        model = torchvision.models.resnet18(weights='IMAGENET1K_V1')
        if num_channel == 1:
            model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        replace_bn_with_gn(model, 32)
        model.fc = nn.Linear(512, num_classes)
        return model


def ResNet34(num_classes=10, num_channel=3, input_size=32):
    if input_size == 32:
        model = ResNet(BasicBlock, [3, 4, 6, 3], num_classes=num_classes, num_channel=num_channel, input_size=input_size)
        replace_bn_with_gn(model, 64, True)
        return model
    else:
        model = torchvision.models.resnet34(weights='IMAGENET1K_V1')
        if num_channel == 1:
            model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        replace_bn_with_gn(model, 32)
#        replace_bn_with_in(model)
        model.fc = nn.Linear(512, num_classes)
        return model


def ResNet50(num_classes=10, num_channel=3, input_size=32):
    if input_size == 32:
        model = ResNet(Bottleneck, [3, 4, 6, 3], num_classes=num_classes, num_channel=num_channel, input_size=input_size)
        replace_bn_with_gn(model, 64, True)
        return model
    else:
        model = torchvision.models.resnet50(weights='IMAGENET1K_V1')
        if num_channel == 1:
            model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        replace_bn_with_gn(model, 32)
#        replace_bn_with_in(model)
        model.fc = nn.Linear(2048, num_classes)
        return model


def ResNet101(num_classes=10, num_channel=3, input_size=32):
    if input_size == 32:
        model = ResNet(Bottleneck, [3, 4, 23, 3], num_classes=num_classes, num_channel=num_channel, input_size=input_size)
        replace_bn_with_gn(model, 64, True)
        return model
    else:
        model = torchvision.models.resnet101(weights='IMAGENET1K_V1')
        if num_channel == 1:
            model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        replace_bn_with_gn(model, 32)
#        replace_bn_with_in(model)
        model.fc = nn.Linear(2048, num_classes)
        return model
    # return ResNet(Bottleneck, [3, 4, 23, 3], num_classes=num_classes, num_channel=num_channel, input_size=input_size)


def ResNet152(num_classes=10, num_channel=3, input_size=32):
    if input_size == 32:
        model = ResNet(Bottleneck, [3, 8, 36, 3], num_classes=num_classes, num_channel=num_channel, input_size=input_size)
        replace_bn_with_gn(model, 64, True)
        return model
    else:
        model = torchvision.models.resnet152(weights='IMAGENET1K_V1')
        if num_channel == 1:
            model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
#        replace_bn_with_in(model)
        replace_bn_with_gn(model, 8)
        model.fc = nn.Linear(2048, num_classes)
        return model


def test():
    net = ResNet18()
    y = net(torch.randn(1, 3, 32, 32))
    print(y.size())


