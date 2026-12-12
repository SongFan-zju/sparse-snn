"""Native Group Neurons at the ImageNet QCFS activation sites."""
from copy import deepcopy
from itertools import islice

import torch
from torch import nn

from src.conversion.group_neuron import GroupSequence, pack_group_time
from src.conversion.qcfs_ecl_resnet18 import AuthorQCFS
from src.imagenet1k import ImageNetECL, ImageNetResNet34


IMAGENET_GN_METHODS = ('gn_sigmoid', 'gn_full_j')


class ImageNetGroupNeuron(nn.Module):
    """Share the static stem and final affine readout across the GN time steps."""
    def __init__(self, source, timesteps, method, *, use_triton=True, fold_vgg_bn=False):
        super().__init__()
        if method not in IMAGENET_GN_METHODS or timesteps not in (2, 4):
            raise ValueError('ImageNet GN supports T=2/4 with Sigmoid or Full J backward')
        self.source = deepcopy(source)
        self.timesteps = timesteps
        self.fast_vgg_convolution = fold_vgg_bn
        sites = [(name, node) for name, node in self.source.named_modules()
                 if isinstance(node, AuthorQCFS)]
        if not sites or any(node.T != 0 for _, node in sites):
            raise ValueError('GN conversion needs a fitted QCFS ANN source')
        for name, node in sites:
            parent, _, leaf = name.rpartition('.')
            sequence = GroupSequence(node.thresh, timesteps, method, use_triton=use_triton)
            setattr(self.source.get_submodule(parent), leaf, sequence)
        if any(isinstance(node, nn.ReLU) for node in self.source.modules()):
            raise ValueError('Unconverted activation in ImageNet source')
        self.to(memory_format=torch.channels_last)
        self.eval()

    def train(self, mode=True):
        super().train(mode)
        for node in self.modules():
            if isinstance(node, nn.BatchNorm2d):
                node.eval()
        return self

    def _vgg_features(self, images):
        source = self.source
        layers = iter(source.features)
        stem_conv, stem_bn = next(layers), next(layers)
        folded = self.fast_vgg_convolution and self.training
        if folded:
            stem = ImageNetECL._folded_convolution(images, stem_conv, stem_bn)
        else:
            stem = stem_bn(stem_conv(images))
        features = pack_group_time(stem, self.timesteps)
        for layer in layers:
            if folded and isinstance(layer, nn.Conv2d):
                features = ImageNetECL._folded_convolution(features, layer, next(layers))
            else:
                features = layer(features)
        features = source.avgpool(features).flatten(1)
        for layer in islice(source.classifier, len(source.classifier) - 1):
            features = layer(features)
        return features

    def forward(self, images, *, prefix_steps=None):
        source = self.source
        images = images.contiguous(memory_format=torch.channels_last)
        if isinstance(source, ImageNetResNet34):
            stem = source.bn1(source.conv1(images))
            if getattr(source, 'maxpool_before_activation', False):
                pooled = pack_group_time(source.maxpool(stem), self.timesteps)
                features = source.features_from_pooled_stem(source.relu(pooled))
            else:
                features = source.features_from_stem(pack_group_time(stem, self.timesteps))
            classifier = source.fc
        else:
            features = self._vgg_features(images)
            classifier = source.classifier[-1]
        trajectory = features.unflatten(0, (self.timesteps, len(images)))
        logits = classifier(trajectory.mean(0))
        if prefix_steps is None:
            return logits
        if not 1 <= prefix_steps < self.timesteps:
            raise ValueError('The prefix must end before the final step')
        return logits, classifier(trajectory[:prefix_steps].mean(0))
