"""Author-compatible CIFAR ResNet20: 3x3 BasicBlocks, widths 16/32/64.

Projection shortcuts match QCFS's ResNet4Cifar (not option-A zero padding).
An identity fourth stage preserves the existing temporal forward interface.
PyTorch module default initialization matches the author implementation.
"""
from torch import nn
from src.models.resnet18_cifar import ResNet18Cifar, BasicBlock, _conv3x3

class ResNet20Cifar(ResNet18Cifar):
    def __init__(self,num_classes=100,base_width=16,*,hidden_widths=None):
        nn.Module.__init__(self)
        self.num_stages=3
        self.in_channels=base_width
        self.conv1=_conv3x3(3,base_width)
        self.bn1=nn.BatchNorm2d(base_width)
        self.relu=nn.ReLU(inplace=False)
        widths = (base_width, base_width*2, base_width*4)
        hidden = widths if hidden_widths is None else tuple(hidden_widths)
        if len(hidden) != len(widths) or any(type(h) is not int or not 1 <= h <= w for h, w in zip(hidden, widths)):
            raise ValueError('ResNet20 requires three positive inner widths no larger than the stage widths')
        self.layer1=self._make_layer(widths[0],1,hidden[0])
        self.layer2=self._make_layer(widths[1],2,hidden[1])
        self.layer3=self._make_layer(widths[2],2,hidden[2])
        self.layer4=nn.Identity()
        self.avgpool=nn.AdaptiveAvgPool2d((1,1))
        self.fc=nn.Linear(base_width*4,num_classes)

    def _make_layer(self,channels,stride,inner):
        first=BasicBlock(self.in_channels,channels,stride,inner_channels=inner)
        self.in_channels=channels
        return nn.Sequential(first, BasicBlock(channels,channels,inner_channels=inner),
                             BasicBlock(channels,channels,inner_channels=inner))

def resnet20_cifar_ann(num_classes=100,base_width=16,*,hidden_widths=None):
    return ResNet20Cifar(num_classes,base_width,hidden_widths=hidden_widths)
