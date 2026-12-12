"""ImageNet-1K data and pretrained, conversion-ready backbones."""
from __future__ import annotations

import hashlib
import math
from itertools import islice
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import datasets, models, transforms

from src.conversion.qcfs_ecl_resnet18 import DualThresholdSequence
from src.models.resnet34_cifar import ResNet34Cifar
from src.tiny_imagenet import MEAN, STD, TinyECL, activation_names, install_qcfs

TRAIN_COUNT = 1_281_167
VAL_COUNT = 50_000


class ImageNetResNet34(ResNet34Cifar):
    """ImageNet stem and separate ReLUs at both sites in each basic block."""

    def __init__(self, *, maxpool_before_activation=False):
        super().__init__(num_classes=1000)
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.maxpool_before_activation = maxpool_before_activation

    def features_from_pooled_stem(self, pooled):
        x = self.layer4(self.layer3(self.layer2(self.layer1(pooled))))
        return self.avgpool(x).flatten(1)

    def features_from_stem(self, stem):
        if self.maxpool_before_activation:
            activation = self.relu(self.maxpool(stem))
        else:
            activation = self.maxpool(self.relu(stem))
        return self.features_from_pooled_stem(activation)

    def forward(self, images):
        return self.fc(self.features_from_stem(self.bn1(self.conv1(images))))


class ImageNetECL(TinyECL):
    """Share a constant-input stem and affine readout during training."""

    allowed_timesteps = (2, 4, 8)

    def __init__(self, source, timesteps, method='ecl', *, fused_events=False,
                 fast_vgg_convolution=False, fused_vgg_pool=False, compact_vgg_charge=False,
                 resnet_channels_last=False, shared_vgg_stem=False, compact_resnet_charge=False,
                 fused_resnet_residual=False, fused_hard_evaluation=False, damp_identity_temporal_credit=False,
                 jitter_initial_voltage=False):
        super().__init__(source, timesteps, method, fused_events=fused_events)
        if fused_hard_evaluation:
            self.enable_fused_hard_evaluation()
        self.fast_vgg_convolution = fast_vgg_convolution
        self.fused_vgg_pool = fused_vgg_pool
        self.compact_vgg_charge = compact_vgg_charge
        self.resnet_channels_last = resnet_channels_last
        self.shared_vgg_stem = shared_vgg_stem
        if jitter_initial_voltage:
            if not isinstance(self.source, ImageNetResNet34) or method != 'density' or timesteps != 8:
                raise ValueError('Initial voltage jitter requires ResNet34 T8 Full J')
            for block in self.source.modules():
                activation = getattr(block, 'relu2', None)
                if isinstance(activation, DualThresholdSequence):
                    activation.jitter_initial_voltage = True
        if damp_identity_temporal_credit:
            if not isinstance(self.source, ImageNetResNet34) or method != 'density' or timesteps != 8:
                raise ValueError('Identity shortcut credit requires ResNet34 T8 Full J')
            for block in self.source.modules():
                activation = getattr(block, 'relu2', None)
                if isinstance(activation, DualThresholdSequence) and len(block.shortcut) == 0:
                    activation.damp_identity_temporal_credit = True
        if compact_resnet_charge:
            if not isinstance(self.source, ImageNetResNet34) or method != 'density':
                raise ValueError('Compact intermediate charge requires ResNet34 Full J')
            for block in self.source.modules():
                first_activation = getattr(block, 'relu1', None)
                if isinstance(first_activation, DualThresholdSequence):
                    # relu1 feeds only conv2; keep relu2 in FP32 for the skip connection.
                    first_activation.conv_consumes_charge = True
        if fused_resnet_residual:
            if not resnet_channels_last:
                raise ValueError('Fused ResNet skip addition requires channels-last training')
            for block in self.source.modules():
                second_activation = getattr(block, 'relu2', None)
                if isinstance(second_activation, DualThresholdSequence):
                    second_activation.fuse_residual_add = True
        if resnet_channels_last:
            if not isinstance(self.source, ImageNetResNet34) or method != 'density':
                raise ValueError('Channels-last SNN training requires ResNet34 Full J')
            for layer in self.source.modules():
                if isinstance(layer, DualThresholdSequence):
                    if layer.threshold.numel() != 1:
                        raise ValueError('Channels-last SNN training requires scalar thresholds')
                    layer.channels_last_currents = True

    def enable_fused_hard_evaluation(self, enabled=True):
        from .conversion.ecl_triangular_triton import hard_sequence_cuda

        for layer in self.source.modules():
            if isinstance(layer, DualThresholdSequence):
                layer.hard_evaluation_kernel = hard_sequence_cuda if enabled else None

    @staticmethod
    def _folded_convolution(images, conv, bn):
        scale = bn.weight * (bn.running_var + bn.eps).rsqrt()
        weight = (conv.weight * scale[:, None, None, None]).contiguous(
            memory_format=torch.channels_last)
        bias = bn.bias + scale * (conv.bias - bn.running_mean)
        return F.conv2d(images, weight, bias, conv.stride, conv.padding, conv.dilation, conv.groups)

    def _fast_vgg_features(self, images):
        # BN running statistics are frozen by TinyECL.train; affine parameters still train.
        source = self.source
        images = images.contiguous(memory_format=torch.channels_last)
        stem = self._folded_convolution(images, source.features[0], source.features[1])
        spatial = stem.permute(0, 2, 3, 1)
        avg_pool = None
        if self.fused_vgg_pool:
            try:
                from .conversion.vgg_avg_pool_triton import avg_pool_2x2 as avg_pool
            except ImportError:
                pass
        use_bf16_charge = (self.compact_vgg_charge and torch.is_autocast_enabled()
                           and torch.get_autocast_dtype('cuda') == torch.bfloat16)
        stem_neuron = source.features[2]
        if self.shared_vgg_stem and getattr(stem_neuron, 'compact_bf16_currents', False):
            charge = stem_neuron.forward_repeated(spatial, output_bf16=use_bf16_charge)
            first = 3
        else:
            charge = spatial.unsqueeze(0).expand(self.timesteps, *spatial.shape).flatten(0, 1)
            first = 2
        features = charge.permute(0, 3, 1, 2)
        layers = iter(enumerate(source.features[first:], start=first))
        for index, layer in layers:
            to_bf16 = (use_bf16_charge and index + 1 < len(source.features)
                       and isinstance(source.features[index + 1], nn.Conv2d))
            if isinstance(layer, nn.Conv2d):
                _, bn = next(layers)
                features = self._folded_convolution(features, layer, bn)
            elif isinstance(layer, DualThresholdSequence):
                currents = features.permute(0, 2, 3, 1).contiguous()
                if getattr(layer, 'compact_bf16_currents', False):
                    charge = layer(currents, output_bf16=to_bf16)
                else:
                    charge = layer(currents.float())
                features = charge.permute(0, 3, 1, 2)
            elif avg_pool is not None and isinstance(layer, nn.AvgPool2d):
                features = avg_pool(features, layer, output_bf16=to_bf16)
            else:
                features = layer(features)
        return features

    def forward(self, images, *, prefix_steps=None):
        if prefix_steps is not None and not 1 <= prefix_steps < self.timesteps:
            raise ValueError('The training prefix must end before the final time step')
        if not torch.is_grad_enabled():
            if prefix_steps is not None:
                raise ValueError('Prefix readout requires gradient-enabled training')
            return super().forward(images)
        source = self.source
        resnet = isinstance(source, ImageNetResNet34)
        if resnet:
            if self.resnet_channels_last:
                images = images.contiguous(memory_format=torch.channels_last)
            stem = source.bn1(source.conv1(images))
            pooled = source.maxpool(stem) if source.maxpool_before_activation else stem
            if self.resnet_channels_last:
                spatial = pooled.permute(0, 2, 3, 1)
                packed = spatial.unsqueeze(0).expand(self.timesteps, *spatial.shape).flatten(0, 1)
                packed = packed.permute(0, 3, 1, 2)
            else:
                packed = pooled.unsqueeze(0).expand(self.timesteps, *pooled.shape).flatten(0, 1)
            if source.maxpool_before_activation:
                features = source.features_from_pooled_stem(source.relu(packed))
            else:
                features = source.features_from_stem(packed)
            classifier = source.fc
        else:
            if self.fast_vgg_convolution:
                features = self._fast_vgg_features(images)
            else:
                stem = source.features[1](source.features[0](images))
                features = stem.unsqueeze(0).expand(self.timesteps, *stem.shape).flatten(0, 1)
                for layer in islice(source.features, 2, None):
                    features = layer(features)
            features = source.avgpool(features).flatten(1)
            for layer in islice(source.classifier, 0, len(source.classifier) - 1):
                if self.fast_vgg_convolution and isinstance(layer, DualThresholdSequence):
                    features = features.float()
                features = layer(features)
            classifier = source.classifier[-1]
        trajectory = features.unflatten(0, (self.timesteps, len(images)))
        final_logits = classifier(trajectory.mean(0))
        if prefix_steps is None:
            return final_logits
        return final_logits, classifier(trajectory[:prefix_steps].mean(0))


def make_model(architecture, *, average_pool=False, maxpool_before_activation=False):
    if maxpool_before_activation and (architecture != 'resnet34' or average_pool):
        raise ValueError('Pre-activation stem pooling requires the native ResNet34 MaxPool')
    if architecture == 'resnet34':
        model = ImageNetResNet34(maxpool_before_activation=maxpool_before_activation)
        if average_pool:
            model.maxpool = nn.AvgPool2d(3, stride=2, padding=1, count_include_pad=False)
        return model
    if architecture != 'vgg16':
        raise ValueError(f'Unknown ImageNet backbone {architecture!r}')
    model = models.vgg16_bn(weights=None, init_weights=False)
    if average_pool:
        for index, layer in enumerate(model.features):
            if isinstance(layer, nn.MaxPool2d):
                model.features[index] = nn.AvgPool2d(2, stride=2)
    return model


def load_initializer(model, architecture, path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if architecture == 'resnet34':
        state = {key.replace('.downsample.', '.shortcut.'): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)


def load_qcfs_initializer(model, path, levels):
    """Reuse a trained QCFS ANN's weights and learned scalar thresholds."""
    state = torch.load(path, map_location='cpu', weights_only=True)
    thresholds = {}
    for name in activation_names(model):
        threshold = float(state[f'{name}.thresh'])
        if not math.isfinite(threshold) or threshold <= 0:
            raise ValueError(f'Invalid pretrained QCFS threshold at {name}')
        thresholds[name] = threshold
    install_qcfs(model, levels, thresholds)
    model.load_state_dict(state, strict=True)
    return thresholds


def load_dataset(root, input_profile=None):
    if input_profile is None:
        normalize = transforms.Normalize(MEAN, STD)
        resize = transforms.Resize(256)
        crop = transforms.RandomResizedCrop(224)
    else:
        if input_profile['input_size'] != [3, 224, 224]:
            raise ValueError('ImageNet comparison requires 224px inputs')
        interpolation = transforms.InterpolationMode(input_profile['interpolation'])
        normalize = transforms.Normalize(input_profile['mean'], input_profile['std'])
        resize = transforms.Resize(int(224/input_profile['crop_pct']), interpolation=interpolation)
        crop = transforms.RandomResizedCrop(224, interpolation=interpolation)
    training = transforms.Compose([
        crop, transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), normalize,
    ])
    evaluation = transforms.Compose([
        resize, transforms.CenterCrop(224), transforms.ToTensor(), normalize,
    ])
    train = datasets.ImageFolder(str(root / 'train'), transform=training)
    val = datasets.ImageFolder(str(root / 'val'), transform=evaluation)
    if len(train) != TRAIN_COUNT or len(val) != VAL_COUNT or len(train.classes) != 1000:
        raise ValueError(f'Expected full ImageNet-1K, got train={len(train)}, val={len(val)}')
    if train.class_to_idx != val.class_to_idx:
        raise ValueError('ImageNet train and validation class mappings differ')
    digest = hashlib.sha256()
    for split, dataset in [('train', train), ('val', val)]:
        prefix = str(Path(dataset.root)) + '/'
        digest.update(split.encode())
        for path, label in dataset.samples:
            digest.update(f'{path.removeprefix(prefix)}\t{label}\n'.encode())
    return train, val, digest.hexdigest()
