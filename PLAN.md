# Project plan

Keeping this small: a local Python demo + notebooks for the two required tasks (no website, database, or auto-counting).

## Tasks

1. **Image dataset (`data_images/`)** - done
   - 997 images across `plastic_bottle` (250), `metal_can` (247), `paper_cardboard` (250), `other` (250).
   - Split into `train/` (797), `val/` (100), and `test/` (100). Keep `test/` untouched during tuning.

2. **Image classifier (`code/model.py`, `code/train.py`, `code/eval.py`)** - done
   - Pretrained `EfficientNet-B0` fine-tuned in PyTorch on Modal T4.
   - Saved to `model/classifier.pt` + `model/labels.json`.
   - Scored 91% accuracy on `data_images/test/` (target was 80%). Errors and confusion matrix are in `tests/`.

3. **Weight dataset + EDA (`data_csv/`, `charts/`)** - next
   - Collect >= 60 weight measurements (`bottles,cans,paper_units,weight_g`), keeping >= 15 rows aside for testing.
   - Define 1 paper unit clearly (e.g. 1 A4 sheet), weigh clean/dry items without container weight.
   - Clean the CSV and export the 4 required charts (bar, scatter, box, correlation heatmap) with titles, units, and short notes.

4. **Weight regression (`LinearRegression`)**
   - Fit scikit-learn `LinearRegression` on train rows, evaluate MAE / MSE / RMSE on the held-out test rows.
   - Save actual vs predicted table and explain what the coefficients mean + where error comes from.

5. **Demo + report (`code/`, `tests/`, `report/`, `evidence/`)**
   - Put both features in one notebook: pick an image -> predicted class + confidence score; enter counts -> estimated total weight (g).
   - Handle common bad inputs (missing files, unreadable image, negative counts).
   - Keep a short bug/fix log, write the 5-8 page report and slides, prep the 3-5 min demo.

## Folders

```text
data_images/   # train/val/test images + SOURCES.md + manifest.csv
data_csv/      # weight measurements
model/         # saved classifier and regression model
code/          # scripts, notebooks, requirements.txt
charts/        # 4 EDA plots
tests/         # metrics, predictions, confusion matrix, bug log
report/        # report and slides
evidence/      # work log and notes
```
