"""Quick sanity check on data_images/ counts, unreadable files, and split leaks."""

from pathlib import Path
from PIL import Image

ROOT = Path("data_images")
SPLITS = ["train", "val", "test"]
CLASSES = ["plastic_bottle", "metal_can", "paper_cardboard", "other"]


def main():
    seen = {}
    bad = []
    total = 0

    for split in SPLITS:
        counts = {}
        for cls in CLASSES:
            folder = ROOT / split / cls
            files = sorted(folder.glob("*.jpg"))
            counts[cls] = len(files)
            total += len(files)
            for p in files:
                if p.name in seen:
                    print(f"duplicate filename across splits: {p} vs {seen[p.name]}")
                seen[p.name] = p
                try:
                    with Image.open(p) as im:
                        im.verify()
                except Exception as e:
                    bad.append((p, str(e)))
        print(f"{split:5s}: {counts} (sum={sum(counts.values())})")

    print(f"total: {total}, unreadable: {len(bad)}")
    for p, err in bad:
        print(f"  bad: {p} -> {err}")


if __name__ == "__main__":
    main()
