"""How many labelled images does "Train a model on my labels" need?

Fine-tunes YOLO11n on growing subsets of a dataset's training split (as a user would
after labelling 25, 50, 100, ... images in the app) and evaluates each model on the
same test split. Default: car parts (run scripts/prepare_carparts.py first).

    python eval/learning_curve.py --sizes 25 50 100 200 --epochs 15 --imgsz 512 --no-flip
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from pathlib import Path

import yaml

from common import DATASETS, RESULTS, save_json
from eval_detector import evaluate
from common import yolo_split_to_coco

ROOT = Path(__file__).resolve().parents[1]


def subset(src: Path, n: int, dst: Path) -> Path:
    cfg = yaml.safe_load((src / f"{src.name}.yaml").read_text())
    files = sorted((src / "images" / "train").iterdir())
    random.Random(0).shuffle(files)
    if dst.exists():
        shutil.rmtree(dst)
    for kind in ("images", "labels"):
        (dst / kind / "train").mkdir(parents=True)
    for f in files[:n]:
        os.symlink(f.resolve(), dst / "images" / "train" / f.name)
        lbl = src / "labels" / "train" / (f.stem + ".txt")
        if lbl.exists():
            os.symlink(lbl.resolve(), dst / "labels" / "train" / lbl.name)
    root = Path(cfg["path"])
    out = dst / "data.yaml"
    out.write_text(yaml.safe_dump({"path": str(dst.resolve()), "train": "images/train",
                                   "val": str(root / "images" / "val"), "names": cfg["names"]}))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATASETS / "carparts"))
    ap.add_argument("--sizes", type=int, nargs="+", default=[25, 50, 100, 200])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--no-flip", action="store_true", help="labels depend on left/right")
    ap.add_argument("--out", default="carparts")
    args = ap.parse_args()

    from ultralytics import YOLO

    src = Path(args.data)
    cfg = yaml.safe_load((src / f"{src.name}.yaml").read_text())
    names = [cfg["names"][i] for i in sorted(cfg["names"])]
    gt = yolo_split_to_coco(src, "test", names)
    out_dir = RESULTS / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = ROOT / "data" / "weights"
    rows = []
    path = out_dir / "learning_curve.json"
    if path.exists():
        rows = json.loads(path.read_text())
    done = {r["n_train"] for r in rows}
    for n in args.sizes:
        if n in done:
            continue
        data = subset(src, n, ROOT / "runs" / "lc" / f"n{n}" / "dataset")
        model = YOLO(str(weights_dir / "yolo11n.pt"))
        model.train(data=str(data), epochs=args.epochs, imgsz=args.imgsz, batch=16, device="cpu", workers=0,
                    seed=0, plots=False, verbose=False, fliplr=0.0 if args.no_flip else 0.5,
                    project=str(ROOT / "runs" / "lc"), name=f"n{n}", exist_ok=True)
        w = weights_dir / f"lc-{args.out}-n{n}.pt"
        shutil.copy(ROOT / "runs" / "lc" / f"n{n}" / "weights" / "best.pt", w)
        r = evaluate(str(w), gt, src / "images" / "test", 0.3, out_dir / "lc")
        rows.append({"n_train": n, "mAP50": round(r["mAP50"], 3), "mAP50_95": round(r["mAP50_95"], 3),
                     "found": r["gt_objects_covered_by_correct_suggestion"],
                     "boxes_to_draw": r["boxes_to_draw_assisted"], "boxes_total": r["boxes_to_draw_manual"]})
        rows.sort(key=lambda r: r["n_train"])
        save_json(rows, path)
        print(rows[-1], flush=True)


if __name__ == "__main__":
    main()
