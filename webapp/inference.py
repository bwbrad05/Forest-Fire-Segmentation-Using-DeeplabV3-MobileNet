"""Burned-area inference and area estimation for the web demo.

The model was trained on 8-band Landsat-8 tiles (B1-B7 and B9) of the Indonesian
burned-area dataset (Prabowo et al., 2022): Level-1 top-of-atmosphere reflectance
rescaled to uint16 (0-65,535, nodata = 0), in EPSG:4326 at 0.00025 degrees, z-scored
per band with the dataset statistics. Everything here
reproduces that preprocessing exactly, then:

* predicts images of any size with overlapping 512x512 windows,
* averages several checkpoints (optional ensemble) and 8-way TTA (optional),
* computes the burned area from the georeferenced pixel size: geodesic cell areas
  for geographic CRSs (e.g. EPSG:4326), |a*e| for projected CRSs (e.g. UTM).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lightning_modules.indonesia_datamodule import LANDSAT8_MEANS, LANDSAT8_STDS  # noqa: E402
from neural_net import DeepLabV3Plus, DeepLabV3PlusMobileViT  # noqa: E402
from utils.tta import tta_predict  # noqa: E402

TILE = 512
BAND_NAMES = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B9")
# Collection 2 Level-2 has no B9 (cirrus). In the training data B9 is almost empty
# (ToA cirrus reflectance ~0.001; per-tile median 51-1410 DN, typically ~78), so a
# constant typical value is used when the source has no B9.
B9_FILL_DN = 78.0
TOA_SCALE = 1.0 / 65535.0     # training DN -> ToA reflectance


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #

def find_checkpoints(run_dir: str | Path, folds: Iterable[int] = (0,)) -> list[Path]:
    """Best checkpoint of each requested fold of a cross-validation run directory."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from per_image_metrics import best_checkpoint
    return [best_checkpoint(Path(run_dir) / f"fold{k}")[0] for k in folds]


def load_models(ckpts: Sequence[str | Path], device: str = "auto"):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    models = []
    for ck in ckpts:
        hp = torch.load(ck, map_location="cpu", weights_only=False)["hyper_parameters"]
        cls = DeepLabV3Plus if "encoder_name" in hp else DeepLabV3PlusMobileViT
        m = cls.load_from_checkpoint(ck, map_location=device, encoder_weights=None).to(device).eval()
        n_in = int(hp.get("in_channels", hp.get("n_channels", 8)))
        if n_in != 8:
            raise ValueError(f"{ck}: the web demo expects an 8-band model, this one takes {n_in}.")
        models.append(m)
    return models, device


# --------------------------------------------------------------------------- #
# Preprocessing and prediction
# --------------------------------------------------------------------------- #

def normalise(dn: np.ndarray) -> torch.Tensor:
    """(8, H, W) DN -> z-scored float tensor, exactly as in IndonesiaDataset."""
    x = torch.from_numpy(dn.astype(np.float32))
    return (x - LANDSAT8_MEANS.view(-1, 1, 1)) / (LANDSAT8_STDS.view(-1, 1, 1) + 1e-8)


def _windows(n: int, tile: int, stride: int) -> list[int]:
    if n <= tile:
        return [0]
    starts = list(range(0, n - tile + 1, stride))
    if starts[-1] != n - tile:
        starts.append(n - tile)
    return starts


@torch.no_grad()
def predict_probability(dn: np.ndarray, models, device: str, tta: bool = False,
                        overlap: int = 64, progress=None) -> np.ndarray:
    """Burned-class probability (H, W) for an (8, H, W) DN image of any size.

    Windows of 512x512 overlap by ``overlap`` pixels and are blended with a smooth
    weight so window borders leave no seams. Images smaller than 512 are padded
    with nodata and cropped back.
    """
    _, h, w = dn.shape
    ph, pw = max(h, TILE), max(w, TILE)
    if (ph, pw) != (h, w):
        pad = np.zeros((dn.shape[0], ph, pw), dtype=dn.dtype)
        pad[:, :h, :w] = dn
        dn = pad
    x = normalise(dn)
    stride = TILE - overlap
    ramp = np.minimum(np.arange(TILE) + 1, np.arange(TILE)[::-1] + 1).astype(np.float32)
    weight = np.minimum.outer(np.minimum(ramp, overlap or TILE), np.minimum(ramp, overlap or TILE))
    weight = torch.from_numpy(weight / weight.max())
    acc = torch.zeros(ph, pw)
    wsum = torch.zeros(ph, pw)
    rows, cols = _windows(ph, TILE, stride), _windows(pw, TILE, stride)
    total, done = len(rows) * len(cols), 0
    use_amp = device == "cuda"
    for r in rows:
        for c in cols:
            patch = x[:, r:r + TILE, c:c + TILE].unsqueeze(0).to(device)
            probs = []
            for m in models:
                with torch.autocast(device_type="cuda", enabled=use_amp):
                    p = tta_predict(m, patch) if tta else torch.softmax(m(patch), dim=1)
                probs.append(p[0, 1].float().cpu())
            p = torch.stack(probs).mean(0)
            acc[r:r + TILE, c:c + TILE] += p * weight
            wsum[r:r + TILE, c:c + TILE] += weight
            done += 1
            if progress is not None:
                progress(done / total, desc=f"Prediksi jendela {done}/{total}")
    prob = (acc / wsum.clamp_min(1e-6)).numpy()[:h, :w]
    return prob


# --------------------------------------------------------------------------- #
# Area
# --------------------------------------------------------------------------- #

@dataclass
class AreaResult:
    burned_px: int
    valid_px: int
    burned_m2: float
    valid_m2: float
    pixel_note: str

    @property
    def burned_ha(self):
        return self.burned_m2 / 1e4

    @property
    def burned_km2(self):
        return self.burned_m2 / 1e6

    @property
    def burned_share(self):
        return self.burned_m2 / self.valid_m2 if self.valid_m2 else float("nan")


def pixel_areas(shape, transform, crs) -> tuple[np.ndarray, str]:
    """Area in m2 of each pixel row (broadcastable to ``shape``) and a short note."""
    h, w = shape
    if crs is not None and crs.is_projected:
        a = abs(transform.a * transform.e - transform.b * transform.d)
        unit = crs.linear_units_factor[1] if hasattr(crs, "linear_units_factor") else 1.0
        area = a * unit * unit
        return np.full((h, 1), area), f"{np.sqrt(area):.1f} m x {np.sqrt(area):.1f} m per piksel ({crs.to_string()})"
    # geographic: exact geodesic area of every cell in a row on the WGS84 ellipsoid
    from pyproj import Geod
    geod = Geod(ellps="WGS84")
    dx, dy = transform.a, transform.e
    x0, y0 = transform.c, transform.f
    areas = np.empty((h, 1))
    for i in range(h):
        lat_top, lat_bot = y0 + i * dy, y0 + (i + 1) * dy
        lons = [x0, x0 + dx, x0 + dx, x0]
        lats = [lat_top, lat_top, lat_bot, lat_bot]
        areas[i, 0] = abs(geod.polygon_area_perimeter(lons, lats)[0])
    mid = areas[h // 2, 0]
    return areas, f"sekitar {np.sqrt(mid):.1f} m x {np.sqrt(mid):.1f} m per piksel (EPSG:4326, luas geodesik per baris)"


def burned_area(mask: np.ndarray, valid: np.ndarray, transform, crs) -> AreaResult:
    areas, note = pixel_areas(mask.shape, transform, crs)
    burned_m2 = float((mask * areas).sum())
    valid_m2 = float((valid * areas).sum())
    return AreaResult(int(mask.sum()), int(valid.sum()), burned_m2, valid_m2, note)


# --------------------------------------------------------------------------- #
# Visualisation helpers
# --------------------------------------------------------------------------- #

def _stretch(img: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.zeros_like(img, dtype=np.float32)
    for k in range(img.shape[-1]):
        band = img[..., k][valid]
        if band.size == 0:
            continue
        lo, hi = np.percentile(band, [2, 98])
        out[..., k] = np.clip((img[..., k] - lo) / max(hi - lo, 1e-6), 0, 1)
    out[~valid] = 0
    return (out * 255).astype(np.uint8)


def composites(dn: np.ndarray):
    """True colour (B4/B3/B2) and burn composite (B7/B5/B4) as uint8 RGB."""
    refl = dn.astype(np.float32) * TOA_SCALE
    valid = dn[1] > 0
    rgb = _stretch(np.stack([refl[3], refl[2], refl[1]], -1), valid)
    burn = _stretch(np.stack([refl[6], refl[4], refl[3]], -1), valid)
    return rgb, burn, valid


def overlay(rgb: np.ndarray, mask: np.ndarray, cloud: np.ndarray | None = None) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    red = np.array([230, 30, 30], dtype=np.float32)
    out[mask] = 0.45 * out[mask] + 0.55 * red
    if cloud is not None:
        cyan = np.array([80, 200, 255], dtype=np.float32)
        edge = cloud & ~mask
        out[edge] = 0.6 * out[edge] + 0.4 * cyan
    return out.astype(np.uint8)
