import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
import numpy as np


class MaskerDPF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, mask):
        return x * mask

    @staticmethod
    def backward(ctx, grad):
        return grad, None


class MaskerStatic(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, mask):
        ctx.save_for_backward(mask)

        return x * mask

    @staticmethod
    def backward(ctx, grad):
        (mask,) = ctx.saved_tensors

        return grad * mask, None


class MaskerDWA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, mask, alpha, beta, threshold):
        ctx.save_for_backward(mask)
        ctx.alpha = alpha
        ctx.beta = beta
        ctx.f = torch.abs(torch.abs(x) - threshold)
        ctx.b = torch.abs(x)

        return x * mask

    @staticmethod
    def backward(ctx, grad):
        (mask,) = ctx.saved_tensors

        return (
            (grad * (1 - mask) * ctx.f * ctx.alpha) + (grad * mask * ctx.b * ctx.beta),
            None,
            None,
            None,
            None,
            None,
        )


class MaskConv2d(nn.Conv2d):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=True,
        padding_mode="zeros",
    ):
        super(MaskConv2d, self).__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
            padding_mode,
        )
        self.mask = Parameter(torch.ones(self.weight.size()), requires_grad=False)
        self.threshold = Parameter(torch.zeros(1), requires_grad=False)
        self.alpha = 1.0
        self.beta = 1.0
        self.forward_type = "DPF"

    def forward(self, input):
        if self.forward_type.upper() == "DPF":
            masked_weight = MaskerDPF.apply(self.weight, self.mask)

        elif self.forward_type.upper() == "STATIC":
            masked_weight = MaskerStatic.apply(self.weight, self.mask)

        elif self.forward_type.upper() == "DWA":
            masked_weight = MaskerDWA.apply(
                self.weight, self.mask, self.alpha, self.beta, self.threshold
            )
        else:
            raise NotImplementedError

        return super(MaskConv2d, self)._conv_forward(input, masked_weight, self.bias)


class MaskLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=True):
        super(MaskLinear, self).__init__(in_features, out_features, bias)
        self.mask = Parameter(torch.ones(self.weight.size()), requires_grad=False)
        self.threshold = Parameter(torch.zeros(1), requires_grad=False)
        self.alpha = 1.0
        self.beta = 1.0
        self.forward_type = "DPF"

    def forward(self, input):
        if self.forward_type.upper() == "DPF":
            masked_weight = MaskerDPF.apply(self.weight, self.mask)

        elif self.forward_type.upper() == "STATIC":
            masked_weight = MaskerStatic.apply(self.weight, self.mask)

        elif self.forward_type.upper() == "DWA":
            masked_weight = MaskerDWA.apply(
                self.weight, self.mask, self.alpha, self.beta, self.threshold
            )
        else:
            raise NotImplementedError

        return F.linear(input, masked_weight, self.bias)

    def set_forward_type(self, forward_type):
        self.forward_type = forward_type

    def set_alpha_beta(self, alpha, beta):
        self.alpha = alpha
        self.beta = beta

    def set_threshold(self, threshold):
        self.threshold.copy_(torch.from_numpy(np.array(threshold)))
