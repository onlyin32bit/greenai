"""Model architectures, image transforms, and inference helpers."""

from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_model(arch="efficientnet_b0", num_classes=4, pretrained=True, dropout=0.2):
    if arch == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        m = models.efficientnet_b0(weights=w)
        in_f = m.classifier[1].in_features
        m.classifier = nn.Sequential(nn.Dropout(dropout, inplace=True), nn.Linear(in_f, num_classes))
        return m

    if arch == "mobilenet_v3_large":
        w = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        m = models.mobilenet_v3_large(weights=w)
        in_f = m.classifier[3].in_features
        m.classifier[2] = nn.Dropout(dropout, inplace=True)
        m.classifier[3] = nn.Linear(in_f, num_classes)
        return m

    if arch == "resnet18":
        w = models.ResNet18_Weights.DEFAULT if pretrained else None
        m = models.resnet18(weights=w)
        in_f = m.fc.in_features
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, num_classes))
        return m

    raise ValueError(f"unknown arch: {arch}")


def set_backbone_trainable(model, arch, trainable):
    for p in model.parameters():
        p.requires_grad = trainable
    head = model.fc if arch == "resnet18" else model.classifier
    for p in head.parameters():
        p.requires_grad = True


def train_transforms(img_size=224):
    return transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_transforms(img_size=224, mean=None, std=None):
    return transforms.Compose([
        transforms.Resize(int(round(img_size * 256 / 224))),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean or IMAGENET_MEAN, std or IMAGENET_STD),
    ])


def load_model(ckpt_path, device="cpu"):
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")

    ckpt = torch.load(path, map_location=device, weights_only=True)
    arch = ckpt["arch"]
    classes = list(ckpt["classes"])
    img_size = int(ckpt["img_size"])
    dropout = float(ckpt.get("dropout", 0.2))

    model = build_model(arch=arch, num_classes=len(classes), pretrained=False, dropout=dropout)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    tf = eval_transforms(img_size, ckpt.get("mean"), ckpt.get("std"))
    return model, classes, tf, ckpt


def predict_image(model, classes, image_path, tf, device="cpu"):
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    try:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        raise ValueError(f"Could not open image {path}: {e}") from e

    x = tf(rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].cpu().tolist()

    idx = max(range(len(probs)), key=lambda i: probs[i])
    return {
        "label": classes[idx],
        "confidence": float(probs[idx]),
        "probabilities": dict(zip(classes, probs)),
    }
