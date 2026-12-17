"""
common.py - Pixora (FET312) shared code.

Both team members import this file and DO NOT edit it without agreeing.
It fixes everything that A and B must share for a fair comparison:
constants, the track-based train/val split, the training loop, metrics
and the format of the result files.

The split is deterministic: make_split(seed=0) always produces the same
splits.json, so each notebook can rebuild it on its own.
"""
import json, os, random, re, time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------- constants
DATA_ROOT   = "data"
SPLIT_FILE  = "splits.json"
RESULTS_DIR = "results"
CKPT_DIR    = "checkpoints"
NUM_CLASSES = 43
SEEDS       = [0, 1, 2]
SPLIT_SEED  = 0
VAL_FRAC    = 0.15
MAX_EPOCHS  = 25
PATIENCE    = 5
BATCH_SIZE  = 128
NUM_WORKERS = 0          # 0 on Windows + Jupyter, otherwise the loader hangs


# ---------------------------------------------------------------- reproducibility
def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- data
def _download(root: str, split: str) -> None:
    from torchvision.datasets import GTSRB
    GTSRB(root=root, split=split, download=True)


def load_train_samples(root: str = DATA_ROOT):
    """Official GTSRB training images as (paths, labels, tracks).

    Training files are named <track>_<frame>.ppm inside one folder per class,
    e.g. .../Training/00014/00003_00021.ppm -> class 14, track 3.
    The track id is made unique across classes as "<class>_<track>".
    """
    base = os.path.join(root, "gtsrb", "GTSRB", "Training")
    if not os.path.isdir(base):
        _download(root, "train")
    paths, labels, tracks = [], [], []
    for cls_dir in sorted(os.listdir(base)):
        full = os.path.join(base, cls_dir)
        if not os.path.isdir(full):
            continue
        c = int(cls_dir)
        for f in sorted(os.listdir(full)):
            m = re.match(r"(\d+)_(\d+)\.ppm$", f)
            if m:
                paths.append(os.path.join(full, f))
                labels.append(c)
                tracks.append(f"{c}_{m.group(1)}")
    assert len(paths) > 0, f"No training images found under {base}"
    return paths, labels, tracks


def load_test_samples(root: str = DATA_ROOT):
    """Official test set. ONLY notebook _3 calls this, once, at the very end."""
    from torchvision.datasets import GTSRB
    ds = GTSRB(root=root, split="test", download=True)
    paths  = [p for p, _ in ds._samples]
    labels = [int(y) for _, y in ds._samples]
    return paths, labels


def make_split(root: str = DATA_ROOT, seed: int = SPLIT_SEED,
               val_frac: float = VAL_FRAC, path: str = SPLIT_FILE) -> dict:
    """Track-based, class-stratified split of the training set.

    All frames of one track go to the same side, so near-identical frames
    never appear in both train and val (no leakage). In every class about
    val_frac of the tracks go to validation. Saved as indices in splits.json.
    """
    paths, labels, tracks = load_train_samples(root)
    rng = random.Random(seed)
    tracks_by_class = defaultdict(set)
    for y, t in zip(labels, tracks):
        tracks_by_class[y].add(t)
    val_tracks = set()
    for y in sorted(tracks_by_class):
        ts = sorted(tracks_by_class[y])
        rng.shuffle(ts)
        n_val = max(1, round(len(ts) * val_frac))
        val_tracks.update(ts[:n_val])
    train_idx = [i for i, t in enumerate(tracks) if t not in val_tracks]
    val_idx   = [i for i, t in enumerate(tracks) if t in val_tracks]
    split = {"seed": seed, "val_frac": val_frac,
             "n_total": len(paths), "train": train_idx, "val": val_idx}
    with open(path, "w") as f:
        json.dump(split, f)
    return split


def get_split(root: str = DATA_ROOT, path: str = SPLIT_FILE) -> dict:
    """Load splits.json, or rebuild it (identically) if it is missing."""
    if os.path.exists(path):
        with open(path) as f:
            split = json.load(f)
    else:
        split = make_split(root, path=path)
    paths, labels, tracks = load_train_samples(root)
    assert split["n_total"] == len(paths), "splits.json does not match the data folder"
    tr = {tracks[i] for i in split["train"]}
    va = {tracks[i] for i in split["val"]}
    assert not (tr & va), "a track appears in both train and val"
    return split


class ImageList(Dataset):
    """Images from a list of paths with labels; the transform decides the input."""
    def __init__(self, paths, labels, transform=None):
        self.paths, self.labels, self.transform = list(paths), list(labels), transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[i]


def make_datasets(train_tf, eval_tf, root: str = DATA_ROOT, fraction: float = 1.0,
                  seed: int = SPLIT_SEED):
    """Train and val datasets from the shared split.

    fraction < 1 keeps that share of the TRAIN tracks (per class) for the
    data-efficiency experiment; val is never reduced.
    """
    paths, labels, tracks = load_train_samples(root)
    split = get_split(root)
    tr_idx = split["train"]
    if fraction < 1.0:
        rng = random.Random(seed)
        by_class = defaultdict(set)
        for i in tr_idx:
            by_class[labels[i]].add(tracks[i])
        keep = set()
        for y in sorted(by_class):
            ts = sorted(by_class[y]); rng.shuffle(ts)
            keep.update(ts[:max(1, round(len(ts) * fraction))])
        tr_idx = [i for i in tr_idx if tracks[i] in keep]
    pick = lambda idx: ([paths[i] for i in idx], [labels[i] for i in idx])
    train_ds = ImageList(*pick(tr_idx), transform=train_tf)
    val_ds   = ImageList(*pick(split["val"]), transform=eval_tf)
    return train_ds, val_ds


def make_loader(ds, shuffle: bool, batch_size: int = BATCH_SIZE):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available())


def compute_mean_std(ds):
    """Per-channel mean/std of a dataset whose transform ends in ToTensor()."""
    loader = make_loader(ds, shuffle=False, batch_size=256)
    n, s, s2 = 0, torch.zeros(3), torch.zeros(3)
    for x, _ in loader:
        n  += x.numel() / 3
        s  += x.sum(dim=(0, 2, 3))
        s2 += (x ** 2).sum(dim=(0, 2, 3))
    mean = s / n
    std  = (s2 / n - mean ** 2).sqrt()
    return mean.tolist(), std.tolist()


# ---------------------------------------------------------------- metrics
def metrics(y_true, y_pred) -> dict:
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class_recall": recall_score(y_true, y_pred, average=None,
                                         labels=list(range(NUM_CLASSES)),
                                         zero_division=0).tolist(),
    }


def count_params(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# ---------------------------------------------------------------- training
def run_epoch(model, loader, loss_fn, device, optimizer=None):
    """One pass over the loader. Trains if an optimizer is given, otherwise evaluates."""
    train = optimizer is not None
    model.train(train)
    total_loss, ys, ps = 0.0, [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = loss_fn(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            ys.append(y.cpu()); ps.append(out.argmax(1).cpu())
    ys, ps = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    m = metrics(ys, ps)
    return total_loss / len(loader.dataset), m["acc"], m["macro_f1"]


def fit(model, train_loader, val_loader, optimizer, device, scheduler=None,
        max_epochs: int = MAX_EPOCHS, patience: int = PATIENCE, before_epoch=None,
        verbose: bool = True):
    """Train with early stopping on validation macro-F1.

    Restores the best weights at the end. before_epoch(model) is an optional
    hook called after model.train(), e.g. to keep frozen BatchNorm in eval mode.
    Returns (history, best_epoch, train_time_sec).
    """
    loss_fn = nn.CrossEntropyLoss()
    model.to(device)
    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_macro_f1": []}
    best_f1, best_epoch, best_state, bad = -1.0, 0, None, 0
    t0 = time.time()
    for epoch in range(1, max_epochs + 1):
        if before_epoch is not None:
            model.train(); before_epoch(model)
            tr_loss, tr_acc, _ = _train_epoch_keep_mode(model, train_loader, loss_fn, device, optimizer)
        else:
            tr_loss, tr_acc, _ = run_epoch(model, train_loader, loss_fn, device, optimizer)
        va_loss, va_acc, va_f1 = run_epoch(model, val_loader, loss_fn, device)
        if scheduler is not None:
            scheduler.step()
        for k, v in zip(hist, [tr_loss, tr_acc, va_loss, va_acc, va_f1]):
            hist[k].append(v)
        if verbose:
            print(f"epoch {epoch:2d} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
                  f"val loss {va_loss:.4f} acc {va_acc:.4f} F1 {va_f1:.4f}")
        if va_f1 > best_f1:
            best_f1, best_epoch, bad = va_f1, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                if verbose: print(f"early stop, best epoch {best_epoch}")
                break
    model.load_state_dict(best_state)
    return hist, best_epoch, time.time() - t0


def _train_epoch_keep_mode(model, loader, loss_fn, device, optimizer):
    """Training pass that does not call model.train() (the hook set the modes)."""
    total_loss, ys, ps = 0.0, [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss = loss_fn(out, y)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        total_loss += loss.item() * x.size(0)
        ys.append(y.cpu()); ps.append(out.argmax(1).cpu())
    ys, ps = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    m = metrics(ys, ps)
    return total_loss / len(loader.dataset), m["acc"], m["macro_f1"]


@torch.no_grad()
def predict(model, loader, device):
    """Returns (y_true, y_pred, probs) as numpy arrays. Uses eval mode + no_grad."""
    model.eval(); model.to(device)
    ys, ps, prs = [], [], []
    for x, y in loader:
        out = model(x.to(device))
        prob = out.softmax(1).cpu()
        ys.append(y); ps.append(prob.argmax(1)); prs.append(prob)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy(), torch.cat(prs).numpy()


# ---------------------------------------------------------------- results
def save_result(name: str, seed: int, config: dict, model, history: dict,
                best_epoch: int, val_metrics: dict, train_time_sec: float) -> str:
    """Write results/<name>_seed<k>.json in the agreed format."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    total, trainable = count_params(model) if model is not None else (0, 0)
    out = {"model": name, "seed": seed, "config": config,
           "n_params_total": total, "n_params_trainable": trainable,
           "history": history, "best_epoch": best_epoch,
           "val": {"acc": val_metrics["acc"], "macro_f1": val_metrics["macro_f1"],
                   "per_class_recall": val_metrics.get("per_class_recall")},
           "train_time_sec": train_time_sec}
    path = os.path.join(RESULTS_DIR, f"{name}_seed{seed}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    return path


def save_checkpoint(name: str, seed: int, model) -> str:
    os.makedirs(CKPT_DIR, exist_ok=True)
    path = os.path.join(CKPT_DIR, f"{name}_seed{seed}.pt")
    torch.save(model.state_dict(), path)
    return path


def load_results(pattern: str = ""):
    """All result dicts whose file name contains pattern."""
    if not os.path.isdir(RESULTS_DIR):
        return []
    out = []
    for f in sorted(os.listdir(RESULTS_DIR)):
        if f.endswith(".json") and pattern in f:
            with open(os.path.join(RESULTS_DIR, f)) as fh:
                out.append(json.load(fh))
    return out
