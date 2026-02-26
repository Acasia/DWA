import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import numpy as np


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def cal_sparsity(model):
    mask_nonzeros = 0
    mask_length = 0
    total_weights = 0

    m = unwrap_model(model)
    for name, p in m.named_parameters():
        module_name = ".".join(name.split(".")[:-1])
        module = m
        for n in module_name.split("."):
            module = getattr(module, n)

        if isinstance(module, nn.Conv2d):
            if name.endswith("mask"):
                flat = p.data.view(-1)
                mask_nonzeros += torch.count_nonzero(flat).item()
                mask_length += p.numel()

            if name.endswith("weight"):
                total_weights += p.numel()

    num_zero = mask_length - mask_nonzeros
    sparsity = (num_zero / total_weights) * 100 if total_weights > 0 else 0.0
    return total_weights, num_zero, sparsity


def get_weight_threshold(model, rate, args):
    m = unwrap_model(model)

    imps = []

    for name, p in m.named_parameters():
        if "weight" in name and "mask" not in name:
            module_name = ".".join(name.split(".")[:-1])
            module = m
            for n in module_name.split("."):
                module = getattr(module, n)

            if isinstance(module, nn.Conv2d):
                w = p.data.view(-1)

                if args.prune_imp == "L1":
                    imp = w.abs()
                elif args.prune_imp == "L2":
                    imp = w.pow(2)
                elif args.prune_imp == "grad":
                    if p.grad is None:
                        continue
                    imp = p.grad.data.view(-1).abs()
                elif args.prune_imp == "syn":
                    if p.grad is None:
                        continue
                    imp = (w * p.grad.data.view(-1)).abs()
                else:
                    raise ValueError(f"Unknown prune_imp: {args.prune_imp}")

                imps.append(imp)

    if not imps:
        raise ValueError("No Conv2d weights found (or grads missing for prune_imp).")

    importance_all = torch.cat(imps, dim=0)

    k = int(importance_all.numel() * rate)
    k = max(0, min(k, importance_all.numel() - 1))

    thr = importance_all.kthvalue(k + 1).values.item()
    return thr


def weight_prune(model, threshold, args):
    m = unwrap_model(model)
    state = m.state_dict()

    for name, p in m.named_parameters():
        if "weight" not in name or "mask" in name:
            continue

        module_name = ".".join(name.split(".")[:-1])
        module = m
        for n in module_name.split("."):
            module = getattr(module, n)

        if not isinstance(module, nn.Conv2d):
            continue

        key = name.replace("weight", "mask")
        if key not in state:
            continue

        if args.prune_imp == "L1":
            mat = p.data.abs()
        elif args.prune_imp == "L2":
            mat = p.data.pow(2)
        elif args.prune_imp == "grad":
            if p.grad is None:
                continue
            mat = p.grad.data.abs()
        elif args.prune_imp == "syn":
            if p.grad is None:
                continue
            mat = (p.data * p.grad.data).abs()
        else:
            raise ValueError(f"Unknown prune_imp: {args.prune_imp}")

        state[key].data.copy_((mat > threshold).float())

    m.load_state_dict(state, strict=False)
