"""
evaluasi_inferensi.py

Inference-only improvements on finished cross-validation runs, without retraining:

  * TTA       8-way test-time augmentation (D4: 4 rotations x horizontal flip).
  * ensemble  average of the burned-class probabilities of several seeds' models
              for the same fold (one crossval run per seed).
  * threshold probability threshold for "burned" chosen on the fold's VALIDATION
              split ((k + 1) mod 5, the split used for early stopping), instead of 0.5.
  * area      after thresholding, connected burned regions smaller than a minimum
              area (also chosen on the validation split) are removed.

Threshold and minimum area are never chosen on the test fold, so the reported test
scores stay free of test-set tuning. Metrics are pooled over all pixels of a fold
(as in training) and summarised as mean +/- population std over the five folds.
Single-model rows are averaged over the seeds; "std seed" is the spread of the
per-seed five-fold means.

Usage (GPU idle, from the repo root):
  python scripts/evaluasi_inferensi.py --runs lightning_logs/crossval_abl_cbam_multiseed_seed47 \
      lightning_logs/crossval_abl_cbam_multiseed_seed123 lightning_logs/crossval_abl_cbam_multiseed_seed2024

  # quick check of the pipeline on a few tiles
  python scripts/evaluasi_inferensi.py --runs <dir> --folds 0 --limit 4 --device cpu
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lightning_modules import IndonesiaDataset  # noqa: E402
from neural_net import DeepLabV3Plus, DeepLabV3PlusMobileViT  # noqa: E402
from per_image_metrics import best_checkpoint  # noqa: E402
from utils.tta import tta_predict  # noqa: E402

THRESHOLDS = [round(t, 2) for t in np.arange(0.30, 0.701, 0.05)]
MIN_AREAS = [0, 16, 64, 256, 1024]


def load_model(fold_dir, device):
    ckpt, how = best_checkpoint(fold_dir)
    hp = torch.load(ckpt, map_location="cpu", weights_only=False)["hyper_parameters"]
    cls = DeepLabV3Plus if "encoder_name" in hp else DeepLabV3PlusMobileViT
    model = cls.load_from_checkpoint(ckpt, map_location=device, encoder_weights=None)
    return model.to(device).eval(), ckpt.name, how


@torch.no_grad()
def burned_prob(model, x, tta, device):
    """Probability of the burned class, (H, W) float16 on the CPU."""
    use_amp = device == "cuda"
    with torch.autocast(device_type="cuda", enabled=use_amp):
        if tta:
            p = tta_predict(model, x)
        else:
            p = torch.softmax(model(x), dim=1)
    return p[0, 1].float().cpu().half()


def counts(pred, gt):
    tp = int((pred & gt).sum()); fp = int((pred & ~gt).sum()); fn = int((~pred & gt).sum())
    return tp, fp, fn


def remove_small(pred, min_area):
    if min_area <= 0 or not pred.any():
        return pred
    from scipy import ndimage
    lab, n = ndimage.label(pred)
    if n == 0:
        return pred
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_area
    keep[0] = False
    return keep[lab]


def pooled_scores(c):
    tp, fp, fn = (sum(v[i] for v in c) for i in range(3))
    iou = tp / (tp + fp + fn) if tp + fp + fn else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else float("nan")
    pr = tp / (tp + fp) if tp + fp else float("nan")
    rc = tp / (tp + fn) if tp + fn else float("nan")
    return dict(iou=iou, f1=f1, precision=pr, recall=rc)


def evaluate(probs, gts, thr, min_area):
    c = []
    for p, g in zip(probs, gts):
        pred = p.numpy().astype(np.float32) > thr
        pred = remove_small(pred, min_area)
        c.append(counts(pred, g))
    return pooled_scores(c)


def tune(probs, gts, with_area):
    """Pick the threshold (and minimum area) with the highest pooled IoU on validation."""
    areas = MIN_AREAS if with_area else [0]
    best = (-1.0, 0.5, 0)
    for thr in THRESHOLDS:
        for a in areas:
            iou = evaluate(probs, gts, thr, a)["iou"]
            if iou > best[0]:
                best = (iou, thr, a)
    return best[1], best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="one crossval dir per seed")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--root", default="data/indonesia")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--limit", type=int, default=None, help="max tiles per split (pipeline check only)")
    ap.add_argument("--out", default=None, help="output CSV (default: next to the first run)")
    a = ap.parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    runs = [Path(r) for r in a.runs]
    S = len(runs)

    rows = []  # one row per (method, fold, member) with test scores
    for k in a.folds:
        val_fold = (k + 1) % 5
        data = {}
        for split, f in (("val", val_fold), ("test", k)):
            ds = IndonesiaDataset(root=a.root, folds=[f], augment=False)
            n = len(ds) if a.limit is None else min(a.limit, len(ds))
            items = [ds[i] for i in range(n)]
            data[split] = dict(
                x=[s["post"].float().unsqueeze(0) for s in items],
                gt=[(s["mask"].squeeze() > 0).numpy() for s in items],
            )
        # probs[(member, tta)][split] -> list of (H, W) tensors
        probs = {}
        for si, run in enumerate(runs):
            model, ckpt, how = load_model(run / f"fold{k}", device)
            print(f"fold {k} | {run.name}: {ckpt} ({how})", flush=True)
            for tta in (False, True):
                probs[(si, tta)] = {
                    split: [burned_prob(model, x.to(device), tta, device) for x in data[split]["x"]]
                    for split in ("val", "test")
                }
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
        for tta in (False, True):
            probs[("ens", tta)] = {
                split: [torch.stack([probs[(si, tta)][split][i].float() for si in range(S)]).mean(0).half()
                        for i in range(len(data[split]["x"]))]
                for split in ("val", "test")
            }

        members = list(range(S)) + (["ens"] if S > 1 else [])
        for m in members:
            for tta in (False, True):
                pv, pt = probs[(m, tta)]["val"], probs[(m, tta)]["test"]
                gv, gt = data["val"]["gt"], data["test"]["gt"]
                thr, _ = tune(pv, gv, with_area=False)
                thr2, area2 = tune(pv, gv, with_area=True)
                for post, (t, ar) in (("0,5", (0.5, 0)), ("threshold val", (thr, 0)),
                                      ("threshold + area val", (thr2, area2))):
                    sc = evaluate(pt, gt, t, ar)
                    rows.append(dict(
                        model="ensemble" if m == "ens" else "tunggal",
                        member=m if m == "ens" else runs[m].name,
                        tta=tta, post=post, fold=k, thr=t, min_area=ar, **sc))
            print(f"  fold {k} member {m}: done", flush=True)

    df = pd.DataFrame(rows)
    out = Path(a.out) if a.out else runs[0] / "evaluasi_inferensi.csv"
    df.to_csv(out, index=False)

    print("\n===== Ringkasan (IoU dan F1: rata-rata +- std antar-fold; tunggal dirata-rata atas seed) =====")
    summ = []
    for (mdl, tta, post), g in df.groupby(["model", "tta", "post"], sort=False):
        per_member = g.groupby("member")[["iou", "f1", "precision", "recall"]].mean()
        fold_mean = g.groupby("fold")[["iou", "f1", "precision", "recall"]].mean()
        passes = (8 if tta else 1) * (S if mdl == "ensemble" else 1)
        summ.append(dict(
            konfigurasi=f"{mdl}{' + TTA' if tta else ''} | {post}",
            forward_per_citra=passes,
            iou=fold_mean.iou.mean(), std_fold=fold_mean.iou.std(ddof=0),
            std_seed=per_member.iou.std(ddof=0) if mdl == "tunggal" and len(per_member) > 1 else float("nan"),
            f1=fold_mean.f1.mean(), precision=fold_mean.precision.mean(), recall=fold_mean.recall.mean(),
            thr=", ".join(f"{t:.2f}" for t in g.groupby("fold").thr.first()) if post != "0,5" else "0.50",
            min_area=", ".join(str(int(v)) for v in g.groupby("fold").min_area.first()) if "area" in post else "-",
        ))
    s = pd.DataFrame(summ)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(s.round(4).to_string(index=False))
    s.to_csv(out.with_name(out.stem + "_ringkasan.csv"), index=False)
    print(f"\nwrote {out} and {out.with_name(out.stem + '_ringkasan.csv')}")


if __name__ == "__main__":
    main()
