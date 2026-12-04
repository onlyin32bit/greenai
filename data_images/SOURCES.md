# Image Dataset Notes

## Source

All images come from TrashNet (Gary Thung & Mindy Yang, Stanford CS 229, MIT license):
https://github.com/garythung/trashnet (`dataset-resized.zip`, 512x384).

See `LICENSE-TrashNet.txt` for the license text.

## Split & counts

TrashNet's original 6 folders are broad material buckets (`plastic` includes bags/containers, `metal` includes foil/scrap, etc.), so images were filtered into our 4 target classes and split into train/val/test (997 images total):

| Class | Train | Val | Test | Total |
|---|---:|---:|---:|---:|
| `plastic_bottle` | 200 | 25 | 25 | 250 |
| `metal_can` | 197 | 25 | 25 | 247 |
| `paper_cardboard` | 200 | 25 | 25 | 250 |
| `other` | 200 | 25 | 25 | 250 |
| **Total** | **797** | **100** | **100** | **997** |

`metal_can` stopped at 247 usable can photos instead of duplicating images to pad it to 250. `other` comes from TrashNet's `glass` and `trash` folders. Per-file mapping is in `manifest.csv`.

## Known limits

- Every photo has a plain white background and studio lighting, so accuracy will drop on messy real-world backgrounds or dim phone/webcam shots. Adding some campus photos later would help.
- TrashNet sometimes photographs the same item from multiple angles; near-duplicates were grouped before splitting so copies don't end up in both train and test, though a few similar items could still slip through.
