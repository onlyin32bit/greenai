"""Train the image classifier on Modal (T4 GPU).

Run:
    uv run modal run code/train.py
    uv run modal run code/train.py --arch mobilenet_v3_large
"""

import io
import json
import random
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
CODE = Path(__file__).resolve().parent

app = modal.App("greenai-classifier")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.5.0",
        "torchvision>=0.20.0",
        "pillow>=11.0.0",
        "scikit-learn>=1.5.2",
        "numpy>=2.1.0",
    )
    .add_local_file(CODE / "model.py", "/root/model.py")
    # only mount train & val so test stays untouched
    .add_local_dir(ROOT / "data_images" / "train", "/data/train")
    .add_local_dir(ROOT / "data_images" / "val", "/data/val")
)


def seed_all(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@app.function(image=image, gpu="T4", timeout=900)
def train_gpu(
    arch="efficientnet_b0",
    img_size=224,
    batch_size=32,
    warmup_epochs=5,
    finetune_epochs=15,
    head_lr=1e-3,
    finetune_lr=1e-4,
    seed=42,
):
    import torch
    import torch.nn as nn
    from sklearn.metrics import accuracy_score, f1_score
    from torch.utils.data import DataLoader
    from torchvision import datasets

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    from model import (
        IMAGENET_MEAN,
        IMAGENET_STD,
        build_model,
        eval_transforms,
        set_backbone_trainable,
        train_transforms,
    )

    seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = datasets.ImageFolder("/data/train", transform=train_transforms(img_size))
    val_ds = datasets.ImageFolder("/data/val", transform=eval_transforms(img_size))
    assert train_ds.classes == val_ds.classes
    classes = list(train_ds.classes)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    print(f"device={device}, arch={arch}, train={len(train_ds)}, val={len(val_ds)}, classes={classes}")

    net = build_model(arch=arch, num_classes=len(classes), pretrained=True).to(device)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    def eval_val():
        net.eval()
        loss_sum, n = 0.0, 0
        y_true, y_pred = [], []
        with torch.no_grad():
            for imgs, ys in val_loader:
                imgs, ys = imgs.to(device, non_blocking=True), ys.to(device, non_blocking=True)
                out = net(imgs)
                loss_sum += float(loss_fn(out, ys).item()) * len(ys)
                n += len(ys)
                y_true.extend(ys.cpu().tolist())
                y_pred.extend(out.argmax(1).cpu().tolist())
        return (
            loss_sum / n,
            float(accuracy_score(y_true, y_pred)),
            float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        )

    history = []
    best_key = (-1.0, -1.0, -1e9)
    best_state = None
    best_val = {}
    epoch = 0
    t0 = time.time()

    stages = [
        ("warmup", warmup_epochs, False, head_lr),
        ("finetune", finetune_epochs, True, finetune_lr),
    ]
    for stage, n_epochs, unfreeze, lr in stages:
        set_backbone_trainable(net, arch, trainable=unfreeze)
        params = [p for p in net.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)

        for _ in range(n_epochs):
            epoch += 1
            net.train()
            tr_loss, tr_ok, tr_n = 0.0, 0, 0
            for imgs, ys in train_loader:
                imgs, ys = imgs.to(device, non_blocking=True), ys.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                out = net(imgs)
                loss = loss_fn(out, ys)
                loss.backward()
                opt.step()

                tr_loss += float(loss.item()) * len(ys)
                tr_ok += int((out.argmax(1) == ys).sum().item())
                tr_n += len(ys)

            sched.step()
            tr_loss /= tr_n
            tr_acc = tr_ok / tr_n
            val_loss, val_acc, val_f1 = eval_val()

            history.append({
                "epoch": epoch,
                "stage": stage,
                "train_loss": round(tr_loss, 4),
                "train_acc": round(tr_acc, 4),
                "val_loss": round(val_loss, 4),
                "val_acc": round(val_acc, 4),
                "val_f1": round(val_f1, 4),
            })

            key = (val_f1, val_acc, -val_loss)
            tag = ""
            if key > best_key:
                best_key = key
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                best_val = {"epoch": epoch, "val_loss": val_loss, "val_acc": val_acc, "val_f1": val_f1}
                tag = " *"

            print(
                f"ep {epoch:02d} ({stage:8s}) "
                f"train {tr_loss:.4f} / {tr_acc:.3f} | "
                f"val {val_loss:.4f} / {val_acc:.3f} (f1 {val_f1:.3f}){tag}"
            )

    ckpt = {
        "arch": arch,
        "classes": classes,
        "img_size": img_size,
        "dropout": 0.2,
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "state_dict": best_state,
        "val_metrics": best_val,
        "seed": seed,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    buf = io.BytesIO()
    torch.save(ckpt, buf)
    return {
        "ckpt_bytes": buf.getvalue(),
        "classes": classes,
        "val_metrics": best_val,
        "history": history,
    }


@app.local_entrypoint()
def main(
    arch: str = "efficientnet_b0",
    warmup_epochs: int = 5,
    finetune_epochs: int = 15,
    seed: int = 42,
):
    res = train_gpu.remote(
        arch=arch,
        warmup_epochs=warmup_epochs,
        finetune_epochs=finetune_epochs,
        seed=seed,
    )

    (ROOT / "model").mkdir(exist_ok=True)
    (ROOT / "tests").mkdir(exist_ok=True)

    model_path = ROOT / "model" / "classifier.pt"
    model_path.write_bytes(res["ckpt_bytes"])
    (ROOT / "model" / "labels.json").write_text(json.dumps(res["classes"], indent=2) + "\n")
    (ROOT / "tests" / "training_history.json").write_text(
        json.dumps({"arch": arch, "val_metrics": res["val_metrics"], "history": res["history"]}, indent=2) + "\n"
    )

    vm = res["val_metrics"]
    print(f"\nSaved {model_path.relative_to(ROOT)} ({model_path.stat().st_size / 1e6:.1f} MB)")
    print(f"Best val @ ep {vm['epoch']}: acc={vm['val_acc']:.4f}, f1={vm['val_f1']:.4f}")
