"""
gambar_kualitatif.py

Figure of model predictions for selected tiles, one row per tile:
true colour (B4/B3/B2) | burn composite (B7/B5/B4) | ground truth | prediction | prediction overlay.
Each tile is predicted by the model of the fold in which it is a TEST tile, so the
figure shows genuine test predictions. The per-tile IoU and pixel counts are printed
for the text of the thesis.

  python scripts/gambar_kualitatif.py --run-dir lightning_logs/crossval_abl_cbam_multiseed_seed47 \
      --tiles L8_117062_240919_012 L8_127059_070419_001 --out outputs/bab4-kualitatif-baik.png
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lightning_modules import IndonesiaDataset  # noqa: E402
from neural_net import DeepLabV3Plus, DeepLabV3PlusMobileViT  # noqa: E402
from per_image_metrics import best_checkpoint  # noqa: E402


def stretch(img, valid):
    out = np.zeros_like(img, dtype=np.float32)
    for k in range(img.shape[-1]):
        band = img[..., k][valid]
        if band.size:
            lo, hi = np.percentile(band, [2, 98])
            out[..., k] = np.clip((img[..., k] - lo) / max(hi - lo, 1e-6), 0, 1)
    out[~valid] = 0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="crossval run dir holding fold*/checkpoints")
    ap.add_argument("--tiles", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default="data/indonesia")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    a = ap.parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device

    from lightning_modules.indonesia_datamodule import _read_tif   # rasterio or tifffile fallback
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    wanted = list(a.tiles)
    rows = {}
    for fold in a.folds:
        ds = IndonesiaDataset(root=a.root, folds=[fold], augment=False)
        ids = [s["id"] for s in ds.samples]
        here = [t for t in wanted if t in ids]
        if not here:
            continue
        ckpt, _ = best_checkpoint(Path(a.run_dir) / f"fold{fold}")
        hp = torch.load(ckpt, map_location="cpu", weights_only=False)["hyper_parameters"]
        cls = DeepLabV3Plus if "encoder_name" in hp else DeepLabV3PlusMobileViT
        model = cls.load_from_checkpoint(ckpt, map_location=device, encoder_weights=None).to(device).eval()
        for t in here:
            s = ds[ids.index(t)]
            with torch.no_grad():
                pred = (model(s["post"].float().unsqueeze(0).to(device)).argmax(1)[0] > 0).cpu().numpy()
            gt = s["mask"].squeeze().numpy() > 0
            tp = int((pred & gt).sum()); fp = int((pred & ~gt).sum()); fn = int((~pred & gt).sum())
            iou = tp / (tp + fp + fn) if tp + fp + fn else float("nan")
            dn = _read_tif(Path(a.root) / "images" / f"{t}.tif").numpy().astype(np.float32)
            valid = dn[1] > 0
            rgb = stretch(np.stack([dn[3], dn[2], dn[1]], -1), valid)
            burn = stretch(np.stack([dn[6], dn[4], dn[3]], -1), valid)
            ov = rgb.copy()
            ov[pred] = 0.45 * ov[pred] + 0.55 * np.array([0.9, 0.1, 0.1])
            rows[t] = dict(fold=fold, iou=iou, tp=tp, fp=fp, fn=fn, gt_px=int(gt.sum()), pred_px=int(pred.sum()),
                           panels=[rgb, burn, gt, pred, ov])
            print(f"{t}: fold {fold}  IoU {iou:.3f}  GT {gt.sum():,} px  pred {pred.sum():,} px  "
                  f"TP {tp:,}  FP {fp:,}  FN {fn:,}")
        del model
    missing = [t for t in wanted if t not in rows]
    if missing:
        print("not found in the given folds:", missing)
    order = [t for t in wanted if t in rows]
    titles = ["Citra warna asli", "Komposit B7/B5/B4", "Ground truth", "Prediksi", "Overlay prediksi"]
    fig, axes = plt.subplots(len(order), 5, figsize=(15, 3.3 * len(order)), squeeze=False)
    for i, t in enumerate(order):
        for j, img in enumerate(rows[t]["panels"]):
            ax = axes[i, j]
            ax.imshow(img, cmap="gray" if j in (2, 3) else None, vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(titles[j], fontsize=12)
        axes[i, 0].set_ylabel(f"{t}\nIoU {rows[t]['iou']:.3f}".replace(".", ","), fontsize=10)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150, bbox_inches="tight")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
