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
        if layer_norm:
            self.bn1 = nn.LayerNorm([planes, input_size, input_size])
        else:
            self.bn1 = nn.InstanceNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=1, padding=1, bias=False)
        if layer_norm:
            self.bn2 = nn.LayerNorm([planes, input_size, input_size])
        else:
            self.bn2 = nn.InstanceNorm2d(planes)
        
        #  self.bn2 = nn.BatchNorm2d(planes, track_running_stats=False)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes,
                          kernel_size=1, stride=stride, bias=False),
                #  nn.ReLU(),
                # nn.InstanceNorm2d(self.expansion*planes) 
                nn.LayerNorm([self.expansion*planes, input_size, input_size]) if layer_norm else nn.InstanceNorm2d(self.expansion*planes),
                #  nn.BatchNorm2d(self.expansion*planes, track_running_stats=False),
            )
        self.main_module = nn.Sequential(
                self.conv1,
                self.bn1,
                nn.ReLU(),
                self.conv2,
                self.bn2,
            )

    def forward(self, x):
        #  out = F.relu(self.bn1(self.conv1(x)))
        #  out = self.bn2(self.conv2(out))
        #  out += self.shortcut(x)
        ou1 = self.main_module(x)
        out = ou1 + self.shortcut(x)
        out = F.relu(out)
        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1, input_size=32, layer_norm=True):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        if layer_norm:
        #  self.bn1 = nn.BatchNorm2d(planes, track_running_stats=False)
            self.bn1 = nn.LayerNorm([planes, input_size*stride, input_size*stride])
        else:
            self.bn1 = nn.InstanceNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        #  self.bn2 = nn.BatchNorm2d(planes, track_running_stats=False)
        if layer_norm:
            self.bn2 = nn.LayerNorm([planes, input_size, input_size])
        else:
            self.bn2 = nn.InstanceNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, self.expansion *
                               planes, kernel_size=1, bias=False)
        #  self.bn3 = nn.BatchNorm2d(self.expansion*planes, track_running_stats=False)
        if layer_norm:
            self.bn3 = nn.LayerNorm([self.expansion*planes, input_size, input_size])
        else:
            self.bn3 = nn.InstanceNorm2d(self.expansion*planes)


        self.main_module = nn.Sequential(
                self.conv1,
                self.bn1,
                nn.ReLU(),
                self.conv2,
                self.bn2,
                nn.ReLU(),
                self.conv3,
                self.bn3,
            )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes,
                          kernel_size=1, stride=stride, bias=False),
                #  nn.ReLU(),
                nn.LayerNorm([self.expansion*planes, input_size, input_size]),
                #  nn.BatchNorm2d(self.expansion*planes, track_running_stats=False)
            )
    def forward(self, x):
        #  out = F.relu(self.bn1(self.conv1(x)))
        #  out = F.relu(self.bn2(self.conv2(out)))
        #  out = self.bn3(self.conv3(out))
        #  out += self.shortcut(x)
        out1 = self.main_module(x)
        out = out1 + self.shortcut(x)
        out = F.relu(out)
        return out


class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10, num_channel=3, input_size=32):
        super(ResNet, self).__init__()
        self.in_planes = 64
        if True:
            self.conv1 = nn.Conv2d(num_channel, 64, kernel_size=3,
                                   stride=1, padding=1, bias=False)
            self.bn1 = nn.LayerNorm([64, input_size, input_size])
            self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1, input_size=input_size)
            self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2, input_size=input_size//2)
            self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2, input_size=input_size//4)
            self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2, input_size=input_size//8)
            self.linear = nn.Linear(512*block.expansion * int(input_size / 32)**2, num_classes)
        elif num_channel == 3:
            layer_norm = False
            self.conv1 = nn.Conv2d(num_channel, 64, kernel_size=3,
                                   stride=1, padding=1, bias=False)
            # self.bn1 = nn.LayerNorm([64, input_size, input_size])
            self.bn1 = nn.InstanceNorm2d(64)
            self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1, input_size=input_size, layer_norm=layer_norm)
            self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2, input_size=input_size//2, layer_norm=layer_norm)
            self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2, input_size=input_size//4, layer_norm=layer_norm)
            self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2, input_size=input_size//8, layer_norm=layer_norm)
            self.linear = nn.Linear(512*block.expansion * int(input_size / 32)**2, num_classes)
        
        
        self.avg_pool = nn.AvgPool2d(4,4)
        
        # Initialize 
        # if input_size == 32 or 128:
        # self.init_weights()
        

    def _make_layer(self, block, planes, num_blocks, stride, input_size, layer_norm=True):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride, input_size, layer_norm=layer_norm))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight.data, mode='fan_out')
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight.data, mean=0, std=0.001)
                m.bias.data.zero_()
            # elif isinstance(m, nn.InstanceNorm2d):
            #     m.weight.data.fill_(1)
            #     m.bias.data.zero_()
                
            #  elif isinstance(m, nn.BatchNorm2d):
            #      m.weight.data.fill_(1)
            #      m.bias.data.zero_()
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

            # Replace the BatchNorm3d layer with the GroupNorm layer
            setattr(module, name, group_norm)

        else:
            # Recursively apply to child modules
            replace_bn_with_gn(child, num_groups)

#def replace_bn_with_in(module):
#    """
#    모듈 내의 모든 BatchNorm 레이어(BatchNorm1d, BatchNorm2d, BatchNorm3d)를
#    해당하는 InstanceNorm 레이어로 교체하는 함수.
#    """
#    # 모듈을 순회하며 서브모듈을 찾는다.
#    for name, child in module.named_children():
#        if isinstance(child, nn.BatchNorm1d):
#            setattr(module, name, nn.InstanceNorm1d(child.num_features, affine=True))
#        elif isinstance(child, nn.BatchNorm2d):
#            setattr(module, name, nn.InstanceNorm2d(child.num_features, affine=True))
#        elif isinstance(child, nn.BatchNorm3d):
#            setattr(module, name, nn.InstanceNorm3d(child.num_features, affine=True))
#        else:
#            replace_bn_with_in(child)

def ResNet10(num_classes=10, num_channel=3, input_size=32):
    if input_size == 32:
        return ResNet(BasicBlock, [1, 1, 1, 1], num_classes=num_classes, num_channel=num_channel, input_size=input_size)
    else:
        raise NotImplementedError

def ResNet18(num_classes=10, num_channel=3, input_size=32):
    if input_size == 32:
        return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes, num_channel=num_channel, input_size=input_size)
    else:
        model = torchvision.models.resnet18(weights='IMAGENET1K_V1')
        if num_channel == 1:
            model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        replace_bn_with_gn(model, 8)
        model.fc = nn.Linear(512, num_classes)
        return model


def ResNet34(num_classes=10, num_channel=3, input_size=32):
    if input_size == 32:
        return ResNet(BasicBlock, [3, 4, 6, 3], num_classes=num_classes, num_channel=num_channel, input_size=input_size)
    else:
        model = torchvision.models.resnet34(weights='IMAGENET1K_V1')
        if num_channel == 1:
            model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        replace_bn_with_gn(model, 8)
#        replace_bn_with_in(model)
        model.fc = nn.Linear(512, num_classes)
        return model


def ResNet50(num_classes=10, num_channel=3, input_size=32):
    if input_size == 32:
        return ResNet(Bottleneck, [3, 4, 6, 3], num_classes=num_classes, num_channel=num_channel, input_size=input_size)
    else:
        model = torchvision.models.resnet50(weights='IMAGENET1K_V1')
        if num_channel == 1:
            model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        replace_bn_with_gn(model, 8)
#        replace_bn_with_in(model)
        model.fc = nn.Linear(2048, num_classes)
        return model


def ResNet101(num_classes=10, num_channel=3, input_size=32):
    if input_size == 32:
        return ResNet(Bottleneck, [3, 4, 23, 3], num_classes=num_classes, num_channel=num_channel, input_size=input_size)
    else:
        model = torchvision.models.resnet101(weights='IMAGENET1K_V1')
        if num_channel == 1:
            model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        replace_bn_with_gn(model, 8)
#        replace_bn_with_in(model)
        model.fc = nn.Linear(2048, num_classes)
        return model
    # return ResNet(Bottleneck, [3, 4, 23, 3], num_classes=num_classes, num_channel=num_channel, input_size=input_size)


def ResNet152(num_classes=10, num_channel=3, input_size=32):
    if input_size == 32:
        return ResNet(Bottleneck, [3, 8, 36, 3], num_classes=num_classes, num_channel=num_channel, input_size=input_size)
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


