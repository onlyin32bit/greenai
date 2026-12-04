# GREEN AI

School ML project for Grade 12 Tin hoc (Chuyen de 12.1 BB). The goal is two small tools in Python:
1. Classify a photo of a recyclable item into 4 classes (`plastic_bottle`, `metal_can`, `paper_cardboard`, `other`).
2. Estimate total weight in grams from manual counts of bottles, cans, and paper units using scikit-learn `LinearRegression`.

## Setup

Uses Python 3.12 with `uv` (or plain pip):

```bash
uv sync
# or:
pip install -r code/requirements.txt
```

## Image classifier

The classifier is an `EfficientNet-B0` fine-tuned in PyTorch on 797 training images and picked on 100 validation images (997 images total from TrashNet, see `data_images/SOURCES.md`).

Train on Modal (T4 GPU, uploads `train/` and `val/` only):

```bash
uv run modal run code/train.py
```

Evaluate on the held-out `data_images/test/` split (100 images):

```bash
uv run python code/eval.py
```

Current test result: **91% accuracy** (91/100, macro F1 = 0.9112). Predictions, metrics, confusion matrix, and misclassified examples are saved in `tests/`.

## Status

- [x] Image dataset (`data_images/`, 997 images across 4 classes)
- [x] Image classifier training (`code/train.py`) & test eval (`code/eval.py`)
- [ ] Weight measurements CSV (`data_csv/`) + EDA charts (`charts/`)
- [ ] Weight regression (`LinearRegression`) + combined demo notebook
- [ ] Final report and slides (`report/`)
