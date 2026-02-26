import torch

import csv
import shutil
import pathlib
from copy import deepcopy
from os import remove
from os.path import isfile
from collections import OrderedDict
from torch.utils.tensorboard import SummaryWriter

import numpy as np


def load_model(model, ckpt_file, main_gpu, use_cuda: bool = True, strict=True):
    r"""Load model for training, resume training, evaluation,
    quantization and finding similar kernels for new methods
    """
    if use_cuda:
        checkpoint = torch.load(
            ckpt_file, map_location=lambda storage, loc: storage.cuda(main_gpu)
        )
        try:
            model.load_state_dict(checkpoint, strict)
        except:
            model.module.load_state_dict(checkpoint, strict)
    else:
        checkpoint = torch.load(ckpt_file, map_location=lambda storage, loc: storage)
        try:
            model.load_state_dict(checkpoint)
        except:
            # create new OrderedDict that does not contain `module.`
            new_state_dict = OrderedDict()
            for k, v in checkpoint.items():
                if k[:7] == "module.":
                    name = k[7:]  # remove `module.`
                else:
                    name = k[:]
                new_state_dict[name] = v

            model.load_state_dict(new_state_dict)

    return checkpoint


def save_model(arch_name, dataset, state, ckpt_name="ckpt_best.pth"):
    r"""Save the model (checkpoint) at the training time"""
    dir_ckpt = pathlib.Path("checkpoint")
    dir_path = dir_ckpt / arch_name / dataset
    dir_path.mkdir(parents=True, exist_ok=True)

    if ckpt_name is None:
        ckpt_name = "ckpt_best.pth"
    model_file = dir_path / ckpt_name
    torch.save(state, model_file)


def save_summary(arch_name, dataset, name, summary):
    r"""Save summary i.e. top-1/5 validation accuracy in each epoch
    under `summary` directory
    """
    dir_summary = pathlib.Path("summary")
    dir_path = dir_summary / "csv"
    dir_path.mkdir(parents=True, exist_ok=True)

    file_name = "{}_{}_{}.csv".format(arch_name, dataset, name)
    file_summ = dir_path / file_name

    if summary[0] == 0:
        with open(file_summ, "w", newline="") as csv_out:
            writer = csv.writer(csv_out)
            header_list = [
                "Epoch",
                "Acc@1_train",
                "Acc@5_train",
                "Acc@1_valid",
                "Acc@5_valid",
            ]
            writer.writerow(header_list)
            writer.writerow(summary)
    else:
        file_temp = dir_path / "temp.csv"
        shutil.copyfile(file_summ, file_temp)
        with open(file_temp, "r", newline="") as csv_in:
            with open(file_summ, "w", newline="") as csv_out:
                reader = csv.reader(csv_in)
                writer = csv.writer(csv_out)
                for row_list in reader:
                    writer.writerow(row_list)
                writer.writerow(summary)
        remove(file_temp)


def save_eval(summary):
    r"""Save evaluation results i.e. top-1/5 test accuracy in the `eval.csv` file"""
    dir_summary = pathlib.Path("summary")
    dir_path = dir_summary / "csv"
    dir_path.mkdir(parents=True, exist_ok=True)

    file_summ = dir_path / "eval.csv"
    if not isfile(file_summ):
        with open(file_summ, "w", newline="") as csv_out:
            writer = csv.writer(csv_out)
            header_list = ["ckpt", "Acc@1", "Acc@5"]
            writer.writerow(header_list)
            writer.writerow(summary)
    else:
        file_temp = "temp.csv"
        shutil.copyfile(file_summ, file_temp)
        with open(file_temp, "r", newline="") as csv_in:
            with open(file_summ, "w", newline="") as csv_out:
                reader = csv.reader(csv_in)
                writer = csv.writer(csv_out)
                for row_list in reader:
                    writer.writerow(row_list)
                writer.writerow(summary)
        remove(file_temp)


class AverageMeter(object):
    r"""Computes and stores the average and current value"""

    def __init__(self, name, fmt=":f"):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = "{name} {val" + self.fmt + "} ({avg" + self.fmt + "})"
        return fmtstr.format(**self.__dict__)


class ProgressMeter(object):
    def __init__(self, num_batches, *meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def print(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print("\t".join(entries))

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = "{:" + str(num_digits) + "d}"
        return "[" + fmt + "/" + fmt.format(num_batches) + "]"


class ScoreMeter(object):
    r"""Stores the ground truth and prediction labels
    to compute the f1-score (macro)
    """

    def __init__(self):
        self.label = []
        self.prediction = []
        self.score = None

    def update(self, output, target):
        pred = torch.argmax(output, dim=-1)
        self.prediction += pred.detach().cpu().tolist()
        self.label += target.detach().cpu().tolist()


class MultiStepImageNetLR(torch.optim.lr_scheduler._LRScheduler):
    """
    eta_t = {
        0.1^(t/5)   t in [1, 5]
        0.1         t in [5, 30]
        0.01        t in [31, 60]
        0.001       t in [61, 80]
        0.0001      t in [81, 90]
    }
    (t는 1부터 시작하는 epoch index)
    """

    def __init__(self, optimizer, last_epoch: int = -1):
        # 어떤 torch 버전에서도 안전하게 쓰려고, base_lrs를 직접 저장해둠
        self._group_base_lrs = [pg["lr"] for pg in optimizer.param_groups]
        self._ref_base_lr = self._group_base_lrs[0]
        super().__init__(optimizer, last_epoch=last_epoch)

    @staticmethod
    def _eta_t(t: int) -> float:
        if 1 <= t <= 5:
            return 0.1 ** (t / 5.0)
        elif 5 <= t <= 30:
            return 0.1
        elif 31 <= t <= 60:
            return 0.01
        elif 61 <= t <= 80:
            return 0.001
        elif 81 <= t:
            return 0.0001

    def get_lr(self):
        # last_epoch는 0부터 시작하므로 t = epoch+1
        t = self.last_epoch + 1
        target_lr_ref = self._eta_t(t)

        # param group 간 초기 lr 비율 유지
        lrs = []
        for base_lr in self._group_base_lrs:
            ratio = base_lr / self._ref_base_lr
            lrs.append(target_lr_ref * ratio)
        return lrs


def set_scheduler(optimizer, args):
    if args.scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, args.step_size, args.gamma
        )
    elif args.scheduler == "multistep":
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, args.milestones, args.gamma
        )
    elif args.scheduler == "multistep_imagenet":
        scheduler = MultiStepImageNetLR(optimizer)
    elif args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, args.epochs, eta_min=4e-8
        )
    else:
        print("==> unavailable scheduler!! exit...\n")
        exit()

    return scheduler


def accuracy(output, target, topk=(1,)):
    r"""Computes the accuracy over the $k$ top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = (
                correct[:k].reshape(-1).contiguous().float().sum(0, keepdim=True)
            )
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


def set_arch_name(args):
    r"""Set architecture name"""
    arch_name = deepcopy(args.arch)
    if args.arch in ["resnet"]:
        arch_name += str(args.layers)
    elif args.arch in ["wideresnet"]:
        arch_name += "{}_{}".format(args.layers, int(args.width_mult))

    return arch_name


class SummaryLogger:
    def __init__(self, path):
        super().__init__()
        file_path = "./logs/" + path
        self.logger = SummaryWriter(file_path)

    def add_scalar_group(self, main_tag, tag_scalar_dict, global_step):
        for sub_tag, scalar in tag_scalar_dict.items():
            self.logger.add_scalar(
                main_tag + "/{}".format(sub_tag), scalar, global_step
            )

    def add_max_acc(self, main_tag, tag_scalar_dict):
        for sub_tag, scalar in tag_scalar_dict.items():
            variable_name = main_tag.split("/")[0] + "_{}".format(sub_tag)
            if not hasattr(self, variable_name):
                setattr(self, variable_name, -1)

            current_max_acc = getattr(self, variable_name)
            if current_max_acc <= scalar:
                self.logger.add_scalar(main_tag + "/{}".format(sub_tag), scalar, 0)
                setattr(self, variable_name, scalar)
