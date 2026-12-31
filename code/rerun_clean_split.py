"""Corrected re-run of the class-imbalance comparison (December 2026).

The original notebook repeated the trash photos first and split into training and validation second, so copies of
the same photo landed on both sides. Here the 2,527 images are split first (RandomSplitter, seed 42) and trash photos
are repeated in the TRAINING part only. Every approach is scored on the same 505 validation images.
Model, augmentation, epochs and loss weights follow the notebook.

Usage:  python code/rerun_clean_split.py data/Garbage_classification results.csv 0,1,2
        (image folder, output CSV, training seeds; an optional 4th argument limits the run to named approaches)

The results in reports/clean_split_results.csv came from this script on an Apple GPU. Other hardware can differ slightly.
"""
import csv, hashlib, sys, time
from collections import Counter
from pathlib import Path
import numpy as np, torch
from fastai.vision.all import *
from fastai.vision.augment import Brightness, Contrast

# Apple GPUs lack one resize op (non-divisible adaptive pooling); do that step on the CPU. Same result, no effect on CUDA.
import torch.nn.functional as TF
_pool = TF.adaptive_avg_pool2d
def _pool_cpu(x, size):
    if x.device.type == "mps" and any(o and i % o for i, o in zip(x.shape[-2:], (size if isinstance(size, (tuple, list)) else (size, size)))):
        return _pool(x.cpu(), size).to(x.device)
    return _pool(x, size)
TF.adaptive_avg_pool2d = _pool_cpu

NW = 6
DATA = Path(sys.argv[1]); OUT = Path(sys.argv[2]); SEEDS = [int(s) for s in sys.argv[3].split(",")]; ONLY = sys.argv[4].split(",") if len(sys.argv) > 4 else None

def label_func(f): return f.parent.name

def oversample(train):
    n = Counter(map(label_func, train)); top = max(n.values()); out = []
    for c in sorted(n):
        fs = [f for f in train if label_func(f) == c]
        out += fs * (top // len(fs))
    return out

def tfms(kind):
    if kind == "basic": return aug_transforms(size=224, flip_vert=True) + [Normalize.from_stats(*imagenet_stats)]
    zoom, rot, light = dict(aggressive=(1.5, 30, .4), conservative=(1.1, 10, .2))[kind]
    return aug_transforms(size=224, flip_vert=True, max_zoom=zoom, max_rotate=rot) + [
        Brightness(max_lighting=light), Contrast(max_lighting=light), Normalize.from_stats(*imagenet_stats)]

# name: (augmentation, oversample training part, weighted loss, epochs)
RUNS = {"baseline_1ep": ("basic", False, False, 1), "aggressive_oversample": ("aggressive", True, False, 5),
        "conservative_oversample": ("conservative", True, False, 5), "aggressive_weighted": ("aggressive", False, True, 5),
        "aggressive_oversample_weighted": ("aggressive", True, True, 5), "conservative_plain": ("conservative", False, False, 5)}

def main():
    files = L(sorted(get_image_files(DATA)))
    tr, va = RandomSplitter(seed=42)(files)
    train, valid = list(files[tr]), list(files[va])
    assert not set(train) & set(valid)
    h = {f: hashlib.md5(f.read_bytes()).hexdigest() for f in files}
    print("images", len(files), "train", len(train), "valid", len(valid), "identical photos across the split:", len({h[f] for f in train} & {h[f] for f in valid}))
    print("train", dict(Counter(map(label_func, train)))); print("valid", dict(Counter(map(label_func, valid))))
    # size of the original problem: repeat first, then split
    n = Counter(map(label_func, files)); rep = []
    for c in n:
        fs = [f for f in files if label_func(f) == c]; rep += fs * (max(n.values()) // len(fs))
    t0, v0 = RandomSplitter(seed=42)(rep); seen = {rep[i] for i in t0}; vt = [rep[i] for i in v0 if label_func(rep[i]) == "trash"]
    print("ORIGINAL ORDER: items", len(rep), "valid", len(v0), "trash in valid", len(vt), "with a copy in train", sum(f in seen for f in vt),
          "| other classes with a copy in train", sum(rep[i] in seen for i in v0 if label_func(rep[i]) != "trash"), flush=True)
    new = not OUT.exists(); fh = open(OUT, "a", newline=""); w = csv.writer(fh)
    classes = sorted(n)
    if new: w.writerow(["approach", "seed", "n_valid", "correct", "accuracy"] + [f"{c}_correct" for c in classes] + [f"{c}_n" for c in classes] + ["seconds"])
    for seed in SEEDS:
        for name, (aug, over, weighted, ep) in RUNS.items():
            if ONLY and name not in ONLY: continue
            t = time.time(); set_seed(seed, reproducible=True)
            items = valid + (oversample(train) if over else train)
            db = DataBlock(blocks=(ImageBlock, CategoryBlock), get_items=lambda _: items, get_y=label_func,
                           splitter=IndexSplitter(list(range(len(valid)))), item_tfms=Resize(460), batch_tfms=tfms(aug))
            dls = db.dataloaders(DATA, bs=64, num_workers=NW)
            assert len(dls.valid_ds) == len(valid) and not {str(f) for f in dls.train_ds.items} & {str(f) for f in dls.valid_ds.items}
            kw = {}
            if weighted:
                m = Counter(map(label_func, train))
                kw["loss_func"] = CrossEntropyLossFlat(weight=torch.tensor([len(train) / m[c] for c in dls.vocab], dtype=torch.float32, device=dls.device))
            learn = vision_learner(dls, resnet34, metrics=accuracy, pretrained=True, **kw)
            with learn.no_bar(), learn.no_logging(): 
                learn.fine_tune(ep); p, y = learn.get_preds()
            ok = (p.argmax(1) == y).numpy(); y = y.numpy(); assert list(dls.vocab) == classes
            row = [name, seed, len(y), int(ok.sum()), round(float(ok.mean()), 4)] + [int(ok[y == i].sum()) for i in range(6)] + [int((y == i).sum()) for i in range(6)] + [round(time.time() - t)]
            w.writerow(row); fh.flush(); print(row, flush=True)

if __name__ == "__main__": main()
