"""Download Ultralytics Carparts-seg and build the subset used for the second domain.

    python scripts/prepare_carparts.py            # -> data/datasets/carparts/carparts.yaml
    python scripts/finetune.py --model yolo11n.pt --data data/datasets/carparts/carparts.yaml \
        --epochs 15 --imgsz 512 --device cpu --fliplr 0 --name carparts-yolo11n

The subset mimics a realistic start of an annotation project: 800 labelled training
images (of 3,156), 100 for validation, and the full official test split (276 images)
for evaluation. Polygon labels are kept; the detector trains on their bounding boxes.
"""
from __future__ import annotations

import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
from common import DATASETS, download_and_unzip  # noqa: E402

URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/carparts-seg.zip"


def main() -> None:
    import yaml

    raw = download_and_unzip(URL, DATASETS / "carparts_raw", "carparts-seg.yaml").parent
    names = yaml.safe_load((raw / "carparts-seg.yaml").read_text())["names"]
    dst = DATASETS / "carparts"
    rng = random.Random(0)
    train = sorted((raw / "images/train").iterdir())
    val = sorted((raw / "images/val").iterdir())
    rng.shuffle(train)
    rng.shuffle(val)
    splits = {"train": (train[:800], "train"), "val": (val[:100], "val"),
              "test": (sorted((raw / "images/test").iterdir()), "test")}
    for split, (files, orig) in splits.items():
        for kind in ("images", "labels"):
            (dst / kind / split).mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copy(f, dst / "images" / split / f.name)
            lbl = raw / "labels" / orig / (f.stem + ".txt")
            if lbl.exists():
                shutil.copy(lbl, dst / "labels" / split / lbl.name)
    (dst / "carparts.yaml").write_text(
        f"path: {dst.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in names.items())
    )
    print({s: len(v[0]) for s, v in splits.items()}, "->", dst / "carparts.yaml")


if __name__ == "__main__":
    main()
