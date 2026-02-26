import torch
import torch.nn as nn
import numpy as np


def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):
    """3x3 convolution with padding"""
    return mnn.MaskConv2d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=dilation,
        groups=groups,
        bias=False,
        dilation=dilation,
    )


def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return mnn.MaskConv2d(
        in_planes, out_planes, kernel_size=1, stride=stride, bias=False
    )


def vgg(data="cifar10", **kwargs):
    num_layers = str(kwargs.get("num_layers"))

    # set pruner
    global mnn
    mnn = kwargs.get("mnn")
    assert mnn is not None, "Please specify proper pruning method"

    if data in ["cifar10"]:
        model = VGG(vgg_name="VGG{}".format(num_layers), num_classes=10)
        image_size = 32

    elif data in ["cifar100"]:
        model = VGG(vgg_name="VGG{}".format(num_layers), num_classes=100)
        image_size = 32

    else:
        model = None
        image_size = None

    return model, image_size


class VGG(nn.Module):
    def __init__(self, vgg_name, use_bn=True, num_classes=10):
        cfg = {
            "VGG11": [64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
            "VGG13": [
                64,
                64,
                "M",
                128,
                128,
                "M",
                256,
                256,
                "M",
                512,
                512,
                "M",
                512,
                512,
                "M",
            ],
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

        super(VGG, self).__init__()
        self.features = self._make_layers(cfg[vgg_name], use_bn)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x, forward_type="DPF", alpha=1.0, beta=1.0, threshold=None):
        if forward_type.upper() == "DWA":
            for m in self.modules():
                if isinstance(m, mnn.MaskConv2d):
                    m.alpha = alpha
                    m.beta = beta
                    m.forward_type = forward_type

                    if threshold is not None:
                        m.threshold.copy_(torch.from_numpy(np.array(threshold)))

        elif forward_type.upper() == "DPF":
            for m in self.modules():
                if isinstance(m, mnn.MaskConv2d):
                    m.forward_type = forward_type

        out = self.features(x)
        out = out.view(out.size(0), -1)
        out = self.classifier(out)
        return out

    def _make_layers(self, cfg, use_bn):
        layers = []
        in_channels = 3
        for x in cfg:
            if x == "M":
                layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
            else:
                layers += [conv3x3(in_planes=in_channels, out_planes=x)]
                if use_bn:
                    layers += [nn.BatchNorm2d(x)]
                layers += [nn.ReLU(inplace=True)]
                in_channels = x
        layers += [nn.AvgPool2d(kernel_size=1, stride=1)]
        return nn.Sequential(*layers)
