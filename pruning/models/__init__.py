from .vgg_mask import vgg
from .resnet_imagenet_mask import build_resnet_imagenet
from .resnet_cifar_mask import build_resnet_cifar


def resnet(data="imagenet", **kwargs):
    if "imagenet" in data:
        return build_resnet_imagenet(**kwargs), 224
    elif "cifar" in data:
        return build_resnet_cifar(data=data, **kwargs), 32
