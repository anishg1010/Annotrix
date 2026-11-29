"""Train a detector on a project's own annotations, inside the app.

This is what makes the assistance generalise to new image domains and new classes:
zero-shot models help from the first image but fail on specialised classes (car
parts: mAP@0.5 = 0.02), whereas a small model fine-tuned on a few hundred of the
user's own labelled images works well (0.70). The user labels some images, presses
"Train", and from then on the project's suggestions come from its own model.

The job runs in a background thread: the labelled images are written out as a YOLO
dataset (80/20 train/validation split), a COCO-pretrained YOLO11 model is fine-tuned
on them with Ultralytics, and the best checkpoint becomes the project's detector.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Optional

from . import config, ml
from .db import Annotation, Image, Project
from .export import _yolo_lines

MIN_IMAGES = 8  # fewer labelled images than this cannot be split and trained on sensibly
BASE_MODEL = os.getenv("LA_TRAIN_BASE", "yolo11n.pt")

# project id -> progress; kept in memory (a restart simply forgets running jobs)
jobs: dict[int, dict] = {}
_lock = threading.Lock()


def _split(image_ids: list[int], frac: float) -> dict[int, str]:
    """Deterministic train/val split of exactly round(frac * n) validation images
    (at least one of each when n >= 2): images are ordered by a hash of their id,
    so retraining after labelling more images keeps most earlier assignments."""
    order = sorted(image_ids, key=lambda i: hashlib.md5(str(i).encode()).hexdigest())
    n_val = min(max(round(frac * len(order)), 1), len(order) - 1) if len(order) >= 2 else 0
    return {i: ("val" if k < n_val else "train") for k, i in enumerate(order)}


def build_dataset(
    project: Project, images: list[Image], anns: dict[int, list[Annotation]], out_dir: Path,
    val_frac: float = 0.2,
) -> dict:
    """Write the project's finished images as a YOLO detection dataset.

    Images marked done but without boxes are kept as background examples, which teach
    the model to stay silent on images that contain none of the labels."""
    names = list(project.labels)
    for a in (a for lst in anns.values() for a in lst):
        if a.label not in names:
            names.append(a.label)
    idx = {n: i for i, n in enumerate(names)}

    split = _split([im.id for im in images], val_frac)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    n_boxes = 0
    for im in images:
        s = split[im.id]
        src = config.IMAGES_DIR / im.stored_name
        dst = out_dir / "images" / s / im.stored_name
        try:
            os.link(src, dst)  # no copy when the filesystem allows it
        except OSError:
            shutil.copy(src, dst)
        lines = _yolo_lines(im, anns.get(im.id, []), idx, seg=False)
        n_boxes += len(lines)
        (out_dir / "labels" / s / (Path(im.stored_name).stem + ".txt")).write_text("\n".join(lines))
    yaml = out_dir / "data.yaml"
    yaml.write_text(
        f"path: {out_dir.resolve()}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {json.dumps(n)}\n" for n, i in idx.items())
    )
    return {
        "yaml": str(yaml),
        "names": names,
        "n_train": sum(v == "train" for v in split.values()),
        "n_val": sum(v == "val" for v in split.values()),
        "n_boxes": n_boxes,
    }


def start(pid: int, project: Project, images: list[Image], anns: dict[int, list[Annotation]],
          epochs: int, imgsz: int, fliplr: bool, on_done) -> dict:
    """Prepare the dataset and start training in a background thread."""
    with _lock:
        if any(j.get("running") for j in jobs.values()):
            raise RuntimeError("a model is already training; wait for it to finish")
        run_dir = config.DATA_DIR / "training" / f"project-{pid}"
        ds = build_dataset(project, images, anns, run_dir / "dataset")
        jobs[pid] = {
            "running": True, "epoch": 0, "epochs": epochs, "imgsz": imgsz, "fliplr": fliplr,
            "map50": None, "map50_95": None, "best_map50": None, "error": None, "weights": None,
            "started_at": time.time(), "finished_at": None, "cancel": False,
            **{k: ds[k] for k in ("names", "n_train", "n_val", "n_boxes")},
        }
        job = jobs[pid]
    threading.Thread(target=_worker, args=(pid, job, ds["yaml"], run_dir, on_done), daemon=True).start()
    return job


def _worker(pid: int, job: dict, yaml: str, run_dir: Path, on_done) -> None:
    try:
        from ultralytics import YOLO

        model = YOLO(ml._weights_path(BASE_MODEL))

        def on_batch_end(trainer):
            if job.get("cancel"):
                trainer.stop = True

        def on_epoch_end(trainer):
            m = trainer.metrics or {}
            # the last call comes from the final validation of the best checkpoint
            job["epoch"] = min(trainer.epoch + 1, job["epochs"])
            job["map50"] = round(float(m.get("metrics/mAP50(B)", 0.0)), 3)
            job["map50_95"] = round(float(m.get("metrics/mAP50-95(B)", 0.0)), 3)
            job["best_map50"] = max(job["best_map50"] or 0.0, job["map50"])
            if job.get("cancel"):
                trainer.stop = True

        model.add_callback("on_train_batch_end", on_batch_end)
        model.add_callback("on_fit_epoch_end", on_epoch_end)
        model.train(
            data=yaml, epochs=job["epochs"], imgsz=job["imgsz"], batch=8,
            device=ml.resolve_device(), workers=0, seed=0, plots=False, verbose=False,
            fliplr=0.5 if job["fliplr"] else 0.0, patience=max(10, job["epochs"] // 2),
            project=str(run_dir), name="run", exist_ok=True,
        )
        best = run_dir / "run" / "weights" / "best.pt"
        if job.get("cancel") and job["epoch"] == 0 or not best.exists():
            raise RuntimeError("training was stopped before a model was saved")
        name = f"project{pid}-{time.strftime('%Y%m%d-%H%M%S')}.pt"
        dest = config.WEIGHTS_DIR / name
        shutil.copy(best, dest)
        try:
            from ultralytics.utils.torch_utils import strip_optimizer

            strip_optimizer(str(dest))
        except Exception:  # pragma: no cover - only shrinks the file
            pass
        meta = {k: job[k] for k in ("names", "n_train", "n_val", "n_boxes", "epoch", "epochs", "imgsz",
                                    "fliplr", "map50", "map50_95", "best_map50")}
        meta.update(project_id=pid, base=BASE_MODEL, trained_at=time.strftime("%Y-%m-%d %H:%M"))
        dest.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        job["weights"] = name
        on_done(pid, name)
    except Exception as e:  # surfaced to the UI
        job["error"] = str(e)
    finally:
        job["running"] = False
        job["finished_at"] = time.time()


def model_info(weights: Optional[str]) -> Optional[dict]:
    """Metadata saved next to a model trained in the app (None for other models)."""
    if not weights:
        return None
    p = (config.WEIGHTS_DIR / Path(weights).name).with_suffix(".json")
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def available_models() -> list[dict]:
    """Detector weights in the weights folder that a project can use."""
    skip = ("sam", "yoloe", "world", "mobileclip")
    out = []
    for p in sorted(config.WEIGHTS_DIR.glob("*.pt"), key=lambda p: -p.stat().st_mtime):
        if any(k in p.name.lower() for k in skip):
            continue
        out.append({"weights": p.name, "info": model_info(p.name)})
    return out
