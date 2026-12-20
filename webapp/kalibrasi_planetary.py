"""Harmonise Planetary Computer Level-2 imagery to the training data, and measure the effect.

The training tiles (Prabowo et al., 2022) hold Level-1 top-of-atmosphere (ToA)
reflectance rescaled to uint16 (0-65,535). Planetary Computer only serves Landsat 8/9
as Level-2 surface reflectance (SR), whose atmosphere-corrected values are lower in
the visible bands. This script reads, for one tile per dataset scene, the same area
and date from Planetary Computer, and fits a per-band linear map

    dataset DN  ~=  a_k * PlanetaryComputer DN + b_k

which webapp/planetary.py then applies, so the model sees inputs on the scale it was
trained on. With --run-dir it also reports the model's IoU on those tiles for three
inputs: the original dataset tile, raw Level-2 values, and harmonised Level-2 values.

  python webapp/kalibrasi_planetary.py                        # fit only (no model needed)
  python webapp/kalibrasi_planetary.py --run-dir lightning_logs/crossval_abl_cbam_multiseed_seed47
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import planetary as pc  # noqa: E402

OUT = HERE / "harmonisasi_planetary.json"


def tile_meta(tid: str):
    """L8_PPPRRR_DDMMYY_NNN -> (path, row, 'YYYY-MM-DD')."""
    _, pr, d, _ = tid.split("_")
    return int(pr[:3]), int(pr[3:]), f"20{d[4:6]}-{d[2:4]}-{d[0:2]}"


def fetch_pair(tid, root):
    import rasterio
    with rasterio.open(Path(root) / "images" / f"{tid}.tif") as s:
        ds = s.read().astype(np.float32)
        b = s.bounds
    path, row, date = tile_meta(tid)
    bbox = (b.left, b.bottom, b.right, b.top)
    _, items = pc.search_scenes(bbox, date, date, max_cloud=100, limit=10)
    item = next((it for it in items.values()
                 if int(it.properties.get("landsat:wrs_path", -1)) == path
                 and int(it.properties.get("landsat:wrs_row", -1)) == row), None)
    if item is None:
        return None
    raw, cloud, _, _ = pc.read_aoi(item, bbox, b9_fill_dn=0.0, harmonise=False)
    h, w = min(ds.shape[1], raw.shape[1]), min(ds.shape[2], raw.shape[2])
    return ds[:, :h, :w], raw[:, :h, :w], item.id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data" / "indonesia"))
    ap.add_argument("--max-scenes", type=int, default=40)
    ap.add_argument("--samples", type=int, default=4000, help="pixels sampled per tile for the fit")
    ap.add_argument("--run-dir", help="also evaluate a trained model (cross-validation run directory)")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()

    ids = sorted(p.stem for p in (Path(a.root) / "images").glob("*.tif"))
    by_scene = {}
    for t in ids:
        by_scene.setdefault(t.rsplit("_", 1)[0], t)
    picks = list(by_scene.values())[: a.max_scenes]
    print(f"{len(by_scene)} scenes in the dataset, using one tile from {len(picks)} of them")

    rng = np.random.default_rng(0)
    xs, ys, pairs = [[] for _ in range(7)], [[] for _ in range(7)], []
    for i, tid in enumerate(picks, 1):
        try:
            got = fetch_pair(tid, a.root)
        except Exception as e:  # network or coverage problems: skip the tile
            print(f"[{i}/{len(picks)}] {tid}: skipped ({e.__class__.__name__}: {e})")
            continue
        if got is None:
            print(f"[{i}/{len(picks)}] {tid}: no matching Level-2 scene")
            continue
        ds, raw, item_id = got
        valid = (ds[1] > 0) & (raw[1] > 0)
        idx = np.flatnonzero(valid)
        if idx.size < 1000:
            print(f"[{i}/{len(picks)}] {tid}: too few overlapping pixels")
            continue
        sel = rng.choice(idx, size=min(a.samples, idx.size), replace=False)
        for k in range(7):
            xs[k].append(raw[k].ravel()[sel])
            ys[k].append(ds[k].ravel()[sel])
        pairs.append((tid, item_id))
        print(f"[{i}/{len(picks)}] {tid} <- {item_id}")

    if not pairs:
        raise SystemExit("no tile could be matched; check the network connection")
    fit = {}
    for k, name in enumerate(("B1", "B2", "B3", "B4", "B5", "B6", "B7")):
        x, y = np.concatenate(xs[k]), np.concatenate(ys[k])
        A = np.vstack([x, np.ones_like(x)]).T
        (slope, icpt), *_ = np.linalg.lstsq(A, y, rcond=None)
        r2 = 1 - np.sum((y - (slope * x + icpt)) ** 2) / np.sum((y - y.mean()) ** 2)
        fit[name] = dict(a=float(slope), b=float(icpt), r2=float(r2))
        print(f"{name}: dataset = {slope:.4f} * PC + {icpt:9.1f}   R2 {r2:.3f}")
    fit["_info"] = dict(tiles=[p[0] for p in pairs], items=[p[1] for p in pairs],
                        note="per-band linear map from Planetary Computer Level-2 DN to the dataset's "
                             "Level-1 ToA reflectance x 65535")
    OUT.write_text(json.dumps(fit, indent=2))
    print(f"wrote {OUT}")

    if a.run_dir:
        evaluate(a, pairs, fit)


def evaluate(a, pairs, fit):
    import rasterio
    import inference as inf
    import importlib
    importlib.reload(pc)
    models, device = inf.load_models(inf.find_checkpoints(a.run_dir, a.folds), "auto")
    tot = {k: [0, 0, 0] for k in ("dataset", "L2 mentah", "L2 harmonisasi")}
    for tid, item_id in pairs:
        with rasterio.open(Path(a.root) / "images" / f"{tid}.tif") as s:
            ds = s.read().astype(np.float32)
            b = s.bounds
        with rasterio.open(Path(a.root) / "masks" / f"{tid}_mask.tif") as s:
            gt = s.read(1) > 0
        bbox = (b.left, b.bottom, b.right, b.top)
        _, items = pc.search_scenes(bbox, tile_meta(tid)[2], tile_meta(tid)[2], 100, 10)
        item = items[item_id]
        raw, _, _, _ = pc.read_aoi(item, bbox, inf.B9_FILL_DN, harmonise=False)
        harm, _, _, _ = pc.read_aoi(item, bbox, inf.B9_FILL_DN, harmonise=True)
        h, w = min(gt.shape[0], raw.shape[1]), min(gt.shape[1], raw.shape[2])
        for key, img in (("dataset", ds), ("L2 mentah", raw), ("L2 harmonisasi", harm)):
            img = img[:, :h, :w]
            valid = img[1] > 0
            pred = (inf.predict_probability(img, models, device) > 0.5) & valid
            g = gt[:h, :w] & valid
            tot[key][0] += int((pred & g).sum())
            tot[key][1] += int((pred & ~g).sum())
            tot[key][2] += int((~pred & g).sum())
    print(f"\nIoU of the model on {len(pairs)} matched tiles (pixels pooled):")
    for key, (tp, fp, fn) in tot.items():
        print(f"  {key:<15} IoU {tp / max(tp + fp + fn, 1):.4f}")


if __name__ == "__main__":
    main()
