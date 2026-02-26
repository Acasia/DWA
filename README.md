# Exploring Diverse Sparse Network Structures via Dynamic Pruning with Weight Alignment

Official PyTorch implementation of the paper:  

**Exploring Diverse Sparse Network Structures via Dynamic Pruning with Weight Alignment** accepted at **CIKM 2025**

---

## Abstract

Deep neural networks (DNNs) often require a large number of parameters, which has led to the development of model pruning techniques that remove weight connections. 

In this paper, we propose a new method to maximize the effect of finding sparse patterns through a gradient scaling technique that modifies the weight distribution. 

This approach allows for the exploration of more diverse sparse patterns compared to traditional dynamic pruning methods, leading to the discovery of stable subnetworks. 

Through various experiments, we demonstrate the importance of exploration in finding better sparse patterns. We achieve state-of-the-art performance across multiple network architectures on datasets such as CIFAR-10/100 and ImageNet.

---

## 🛠 Installation

### Requirements

- Python 3.10
- PyTorch 2.1+
- CUDA 12.x
- torchvision
- numpy

### Setup

```bash
conda create -n dwa python=3.10
conda activate dwa
pip install -r requirements.txt
```

---

## 📂 Dataset Preparation

### CIFAR-10 / CIFAR-100

Datasets are automatically downloaded to:

```
data/CIFAR
```

### ImageNet

Prepare ImageNet in the following structure:

```
data/ImageNet
```

---

## 🚀 Training

### ResNet-32 (CIFAR)

```bash
bash dwa_r32.sh
```

### ResNet-56 (CIFAR)

```bash
bash dwa_r56.sh
```

### VGG-19 (CIFAR)

```bash
bash dwa_vgg19.sh
```

### ResNet-50 (ImageNet)

```bash
bash dwa_r50.sh
```
