"""Evaluate model/classifier.pt on data_images/test (or val) and save reports to tests/."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import load_model, predict_image


def plot_cm(cm, classes, split, acc, out_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=classes, yticklabels=classes, cbar=False, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix - {split} (acc={acc * 100:.1f}%)")
    plt.xticks(rotation=20, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_errors(errors, out_path, limit=12):
    if not errors:
        return
    shown = errors[:limit]
    cols = min(4, len(shown))
    rows = math.ceil(len(shown) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.5 * cols, 3.5 * rows))
    axes = [axes] if rows * cols == 1 else list(axes.flat)

    for ax in axes:
        ax.axis("off")

    for ax, r in zip(axes, shown):
        with Image.open(ROOT / r["filepath"]) as im:
            ax.imshow(im.convert("RGB"))
        name = Path(r["filepath"]).name
        ax.set_title(f"{name}\ntrue: {r['true_label']}\npred: {r['pred_label']} ({r['confidence']*100:.1f}%)", fontsize=8.5)

    fig.suptitle(f"Misclassified ({len(shown)}/{len(errors)})", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_eval(model_path, split="test", out_dir=None):
    out_dir = Path(out_dir) if out_dir else ROOT / "tests"
    split_dir = ROOT / "data_images" / split

    net, classes, tf, ckpt = load_model(model_path, device="cpu")

    rows = []
    y_true, y_pred = [], []
    for cls in classes:
        for img_path in sorted((split_dir / cls).glob("*")):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            res = predict_image(net, classes, img_path, tf, device="cpu")
            y_true.append(cls)
            y_pred.append(res["label"])
            row = {
                "filepath": str(img_path.relative_to(ROOT)),
                "true_label": cls,
                "pred_label": res["label"],
                "confidence": round(res["confidence"], 5),
                "correct": res["label"] == cls,
            }
            for c in classes:
                row[f"prob_{c}"] = round(res["probabilities"][c], 5)
            rows.append(row)

    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=classes, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=classes).tolist()
    errors = sorted([r for r in rows if not r["correct"]], key=lambda r: r["confidence"], reverse=True)

    metrics = {
        "split": split,
        "arch": ckpt.get("arch"),
        "samples": len(rows),
        "correct": sum(r["correct"] for r in rows),
        "errors": len(errors),
        "accuracy": round(acc, 4),
        "macro_precision": round(float(prec.mean()), 4),
        "macro_recall": round(float(rec.mean()), 4),
        "macro_f1": round(float(f1.mean()), 4),
        "per_class": {
            c: {"precision": round(float(p), 4), "recall": round(float(r), 4), "f1": round(float(f), 4), "support": int(s)}
            for c, p, r, f, s in zip(classes, prec, rec, f1, sup)
        },
        "confusion_matrix": cm,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["filepath", "true_label", "pred_label", "confidence", "correct"] + [f"prob_{c}" for c in classes]

    with (out_dir / "classification_predictions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    with (out_dir / "classification_errors.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(errors)

    (out_dir / "classification_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    plot_cm(cm, classes, split, acc, out_dir / "confusion_matrix.png")
    plot_errors(errors, out_dir / "error_examples.png")

    print(classification_report(y_true, y_pred, labels=classes, digits=4, zero_division=0))
    print(f"Accuracy on {split}: {acc*100:.2f}% ({metrics['correct']}/{len(rows)}), errors={len(errors)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="model/classifier.pt")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--out", default="tests")
    args = p.parse_args()
    run_eval(ROOT / args.model, split=args.split, out_dir=ROOT / args.out)
