"""Fetch Landsat 8/9 Collection 2 Level-2 imagery from Microsoft Planetary Computer.

https://planetarycomputer.microsoft.com/dataset/landsat-c2-l2

The area of interest is read from the cloud-optimised GeoTIFFs and warped to the grid
of the training data (EPSG:4326, 0.00025 degrees), so the model sees the same pixel
size it was trained on. QA_PIXEL gives an official cloud mask for every pixel.

Radiometry: the training tiles are Level-1 top-of-atmosphere reflectance x 65535,
while Planetary Computer serves Landsat 8/9 only as Level-2 surface reflectance
(Level-1 there covers Landsat 1-5 only). With ``harmonise=True`` each band is mapped
onto the training scale with the per-band linear fit in harmonisasi_planetary.json,
produced by kalibrasi_planetary.py from dataset tiles of the same place and date.
B9 is not part of Level-2 and is filled with a constant (see inference.B9_FILL_DN).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HARMONISATION_FILE = Path(__file__).resolve().parent / "harmonisasi_planetary.json"


def load_harmonisation():
    if not HARMONISATION_FILE.exists():
        return None
    fit = json.loads(HARMONISATION_FILE.read_text())
    return [(fit[b]["a"], fit[b]["b"]) for b in ("B1", "B2", "B3", "B4", "B5", "B6", "B7")]

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "landsat-c2-l2"
# Training band order B1, B2, B3, B4, B5, B6, B7 (+ B9 filled) -> Level-2 asset keys
ASSETS = ("coastal", "blue", "green", "red", "nir08", "swir16", "swir22")
RES_DEG = 0.00025
MAX_SIDE_PX = 4096          # about 110 km; keeps a request to a few minutes on CPU

# QA_PIXEL bits (Landsat Collection 2): 1 dilated cloud, 2 cirrus, 3 cloud, 4 cloud shadow
QA_CLOUD_BITS = (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4)


@dataclass
class SceneInfo:
    item_id: str
    date: str
    platform: str
    cloud_cover: float

    def label(self) -> str:
        return f"{self.date} | {self.platform} | awan scene {self.cloud_cover:.1f}% | {self.item_id}"


def _client():
    import planetary_computer
    import pystac_client
    return pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)


def search_scenes(bbox, start: str, end: str, max_cloud: float = 60.0, limit: int = 20):
    """Landsat 8/9 Level-2 scenes intersecting ``bbox`` (lon_min, lat_min, lon_max, lat_max)."""
    search = _client().search(
        collections=[COLLECTION],
        bbox=list(bbox),
        datetime=f"{start}/{end}",
        query={"eo:cloud_cover": {"lt": max_cloud}, "platform": {"in": ["landsat-8", "landsat-9"]}},
        max_items=limit,
    )
    items = list(search.items())
    items.sort(key=lambda it: it.properties.get("eo:cloud_cover", 100))
    infos = [SceneInfo(it.id, it.datetime.strftime("%Y-%m-%d") if it.datetime else "?",
                       it.properties.get("platform", "?"), float(it.properties.get("eo:cloud_cover", float("nan"))))
             for it in items]
    return infos, {it.id: it for it in items}


def read_aoi(item, bbox, b9_fill_dn: float, harmonise: bool = True):
    """(8, H, W) DN, QA cloud mask (H, W), rasterio transform and CRS on the training grid.

    With ``harmonise`` and a calibration file present, B1-B7 are mapped to the
    training data's scale; otherwise the raw Level-2 digital numbers are returned.
    """
    import rasterio
    from rasterio.crs import CRS
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.vrt import WarpedVRT

    lon0, lat0, lon1, lat1 = bbox
    width = int(round((lon1 - lon0) / RES_DEG))
    height = int(round((lat1 - lat0) / RES_DEG))
    if width < 32 or height < 32:
        raise ValueError("Area terlalu kecil; perbesar kotak koordinat.")
    if max(width, height) > MAX_SIDE_PX:
        raise ValueError(f"Area terlalu besar ({width}x{height} piksel). Batas sisi {MAX_SIDE_PX} piksel "
                         f"(sekitar {MAX_SIDE_PX * RES_DEG:.2f} derajat).")
    dst_crs = CRS.from_epsg(4326)
    transform = from_origin(lon0, lat1, RES_DEG, RES_DEG)

    def warp(href, resampling):
        with rasterio.open(href) as src:
            with WarpedVRT(src, crs=dst_crs, transform=transform, width=width, height=height,
                           resampling=resampling, nodata=0) as vrt:
                return vrt.read(1)

    bands = [warp(item.assets[a].href, Resampling.bilinear) for a in ASSETS]
    dn = np.stack(bands).astype(np.float32)
    valid = np.all(dn > 0, axis=0)
    coeffs = load_harmonisation() if harmonise else None
    if coeffs is not None:
        for k, (a, b) in enumerate(coeffs):
            dn[k] = np.clip(a * dn[k] + b, 1, 65535)
    b9 = np.where(valid, b9_fill_dn, 0).astype(np.float32)
    dn = np.concatenate([dn, b9[None]], axis=0)
    dn[:, ~valid] = 0
    qa = warp(item.assets["qa_pixel"].href, Resampling.nearest).astype(np.uint16)
    cloud = ((qa & QA_CLOUD_BITS) > 0) & valid
    return dn, cloud, transform, dst_crs
