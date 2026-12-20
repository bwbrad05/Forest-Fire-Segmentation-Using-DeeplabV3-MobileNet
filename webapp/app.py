"""Web demo: burned-area segmentation of Landsat-8 imagery and burned-area estimation.

Run from the repository root:

  python webapp/app.py --run-dir lightning_logs/crossval_abl_cbam_multiseed_seed47 --folds 0
  python webapp/app.py --ckpt path/to/model.ckpt              # one or more explicit checkpoints
  python webapp/app.py --run-dir ... --folds 0 1 2 3 4        # ensemble of the five fold models

then open http://127.0.0.1:7860 in a browser.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gradio as gr  # noqa: E402

import inference as inf  # noqa: E402
import planetary as pc  # noqa: E402

STATE = {"models": None, "device": None, "ckpts": []}
PREVIEW_MAX = 1600


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def _id(x, decimals: int) -> str:
    """Indonesian number format: 20.144,65"""
    s = f"{x:,.{decimals}f}"
    return s.replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def _preview(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    step = int(np.ceil(max(h, w) / PREVIEW_MAX))
    return img[::step, ::step] if step > 1 else img


def _heatmap(prob: np.ndarray, valid: np.ndarray) -> np.ndarray:
    import matplotlib
    cmap = matplotlib.colormaps["inferno"]
    rgb = (cmap(np.clip(prob, 0, 1))[..., :3] * 255).astype(np.uint8)
    rgb[~valid] = 0
    return rgb


def _write_outputs(mask, prob, valid, transform, crs, summary_rows):
    import rasterio
    out = Path(tempfile.mkdtemp(prefix="burned_"))
    profile = dict(driver="GTiff", height=mask.shape[0], width=mask.shape[1], count=1,
                   transform=transform, crs=crs, compress="deflate")
    with rasterio.open(out / "mask_area_terbakar.tif", "w", dtype="uint8", nodata=255, **profile) as dst:
        dst.write(np.where(valid, mask.astype(np.uint8), 255).astype(np.uint8), 1)
    with rasterio.open(out / "probabilitas_terbakar.tif", "w", dtype="float32", **profile) as dst:
        dst.write(prob.astype(np.float32), 1)
    with open(out / "ringkasan_luas.csv", "w", encoding="utf8") as fh:
        fh.write("besaran,nilai\n")
        for k, v in summary_rows:
            fh.write(f"{k},{v}\n")
    return [str(out / "mask_area_terbakar.tif"), str(out / "probabilitas_terbakar.tif"),
            str(out / "ringkasan_luas.csv")]


def _run(dn, transform, crs, cloud, threshold, tta, ignore_cloud, source_note, progress):
    if STATE["models"] is None:
        raise gr.Error("Model belum dimuat. Jalankan aplikasi dengan --run-dir atau --ckpt.")
    rgb, burn, valid = inf.composites(dn)
    prob = inf.predict_probability(dn, STATE["models"], STATE["device"], tta=tta, progress=progress)
    prob[~valid] = 0
    mask = (prob > threshold) & valid
    cloud_px = 0
    if cloud is not None:
        cloud_px = int(cloud.sum())
        if ignore_cloud:
            mask &= ~cloud
    area = inf.burned_area(mask, valid, transform, crs)
    rows = [
        ("Luas area terbakar (ha)", _id(area.burned_ha, 2)),
        ("Luas area terbakar (km²)", _id(area.burned_km2, 4)),
        ("Persentase dari area citra yang valid", _id(area.burned_share * 100, 2) + "%"),
        ("Jumlah piksel terbakar", _id(area.burned_px, 0)),
        ("Jumlah piksel valid", _id(area.valid_px, 0)),
        ("Ukuran piksel", area.pixel_note.replace(".", ",")),
        ("Ambang probabilitas", _id(threshold, 2)),
        ("Test-time augmentation", "ya (8 arah)" if tta else "tidak"),
        ("Jumlah model (ensemble)", str(len(STATE["models"]))),
    ]
    csv_rows = [("luas_terbakar_ha", f"{area.burned_ha:.4f}"), ("luas_terbakar_km2", f"{area.burned_km2:.6f}"),
                ("persentase_terbakar", f"{area.burned_share * 100:.4f}"), ("piksel_terbakar", area.burned_px),
                ("piksel_valid", area.valid_px), ("ambang", threshold), ("tta", int(tta)),
                ("jumlah_model", len(STATE["models"]))]
    if cloud is not None:
        rows.append(("Piksel awan menurut QA_PIXEL",
                     f"{_id(cloud_px, 0)} ({_id(cloud_px / max(area.valid_px, 1) * 100, 1)}%)"))
        rows.append(("Piksel awan dikeluarkan dari luas", "ya" if ignore_cloud else "tidak"))
        csv_rows += [("piksel_awan_qa", cloud_px), ("awan_dikeluarkan", int(ignore_cloud))]
    md = (f"### Estimasi luas area terbakar: **{_id(area.burned_ha, 1)} ha** ({_id(area.burned_km2, 2)} km²)\n\n"
          f"{source_note}\n\n| Besaran | Nilai |\n|---|---|\n" + "\n".join(f"| {k} | {v} |" for k, v in rows) +
          "\n\n*Estimasi berasal dari prediksi model (IoU rata-rata sekitar 0,70 pada data uji), sehingga "
          "luas sebenarnya dapat berbeda. Model tidak membedakan area terbakar lama dan baru.*")
    files = _write_outputs(mask, prob, valid, transform, crs, csv_rows)
    imgs = [(_preview(rgb), "Warna asli (B4/B3/B2)"), (_preview(burn), "Komposit B7/B5/B4"),
            (_preview(inf.overlay(rgb, mask, cloud)), "Prediksi area terbakar (merah)"
             + (" dan awan QA (biru)" if cloud is not None else "")),
            (_preview(_heatmap(prob, valid)), "Probabilitas terbakar")]
    return imgs, md, files


# --------------------------------------------------------------------------- #
# callbacks
# --------------------------------------------------------------------------- #

def from_upload(file, threshold, tta, progress=gr.Progress()):
    import rasterio
    if file is None:
        raise gr.Error("Unggah berkas GeoTIFF terlebih dahulu.")
    with rasterio.open(file if isinstance(file, str) else file.name) as src:
        dn = src.read().astype(np.float32)
        transform, crs = src.transform, src.crs
    if dn.shape[0] == 7:          # B1-B7 without B9
        valid = np.all(dn > 0, axis=0)
        dn = np.concatenate([dn, np.where(valid, inf.B9_FILL_DN, 0)[None].astype(np.float32)])
    if dn.shape[0] != 8:
        raise gr.Error(f"GeoTIFF harus berisi 8 pita (B1-B7, B9) atau 7 pita (B1-B7); berkas ini {dn.shape[0]} pita.")
    note = f"Sumber: berkas unggahan, {dn.shape[2]}x{dn.shape[1]} piksel, CRS {crs.to_string() if crs else 'tidak ada'}."
    if crs is None:
        raise gr.Error("GeoTIFF tidak memiliki georeferensi, sehingga luas tidak dapat dihitung.")
    return _run(dn, transform, crs, None, threshold, tta, False, note, progress)


def search(lon0, lat0, lon1, lat1, start, end, max_cloud):
    bbox = (float(lon0), float(lat0), float(lon1), float(lat1))
    if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
        raise gr.Error("Koordinat tidak valid: bujur/lintang minimum harus lebih kecil dari maksimum.")
    infos, items = pc.search_scenes(bbox, start, end, max_cloud)
    STATE["items"] = items
    if not infos:
        raise gr.Error("Tidak ada scene Landsat 8/9 yang cocok. Perlebar rentang tanggal atau batas awan.")
    labels = [i.label() for i in infos]
    return gr.update(choices=labels, value=labels[0]), f"Ditemukan {len(labels)} scene (urut dari awan terendah)."


def from_planetary(choice, lon0, lat0, lon1, lat1, threshold, tta, ignore_cloud, progress=gr.Progress()):
    if not choice:
        raise gr.Error("Cari dan pilih scene terlebih dahulu.")
    item = STATE.get("items", {}).get(choice.split(" | ")[-1])
    if item is None:
        raise gr.Error("Scene tidak ditemukan; ulangi pencarian.")
    progress(0, desc="Mengunduh dan memotong citra dari Planetary Computer")
    bbox = (float(lon0), float(lat0), float(lon1), float(lat1))
    try:
        dn, cloud, transform, crs = pc.read_aoi(item, bbox, inf.B9_FILL_DN)
    except ValueError as e:
        raise gr.Error(str(e))
    if not (dn[1] > 0).any():
        raise gr.Error("Scene tidak menutupi area yang dipilih.")
    note = (f"Sumber: Planetary Computer `{item.id}` ({choice.split(' | ')[0]}), dipotong ke "
            f"[{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}] dan diproyeksikan ke EPSG:4326 0,00025° "
            f"({dn.shape[2]}x{dn.shape[1]} piksel). Nilai Level-2 (surface reflectance) "
            + ("diharmonisasi ke skala ToA data latih" if pc.load_harmonisation() else
               "BELUM diharmonisasi (jalankan webapp/kalibrasi_planetary.py)")
            + "; pita B9 diisi nilai konstan.")
    return _run(dn, transform, crs, cloud, threshold, tta, ignore_cloud, note, progress)


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #

def build_ui():
    with gr.Blocks(title="Segmentasi Area Kebakaran Hutan dan Lahan") as demo:
        gr.Markdown(
            "# Segmentasi Area Kebakaran Hutan dan Lahan\n"
            "DeepLabV3+ dengan *backbone* MobileViT-XXS dan CBAM pada citra Landsat-8. "
            "Masukkan citra, lalu model memprediksi area terbakar dan menghitung estimasi luasnya.\n\n"
            f"Model: {len(STATE['ckpts'])} *checkpoint* pada perangkat `{STATE['device']}`.")
        with gr.Row():
            with gr.Column(scale=1):
                threshold = gr.Slider(0.3, 0.7, value=0.5, step=0.05, label="Ambang probabilitas terbakar")
                tta = gr.Checkbox(False, label="Test-time augmentation (8 arah, lebih akurat, 8x lebih lama)")
                with gr.Tab("Unggah GeoTIFF"):
                    gr.Markdown("GeoTIFF Landsat-8 bergeoreferensi dalam format dataset: reflektansi ToA "
                                "(Level-1) dikali 65.535, urutan pita B1-B7 dan B9, nilai 0 = nodata.")
                    file = gr.File(label="Citra GeoTIFF", file_types=[".tif", ".tiff"])
                    run_up = gr.Button("Prediksi", variant="primary")
                with gr.Tab("Planetary Computer"):
                    gr.Markdown("Ambil citra Landsat 8/9 Level-2 langsung dari "
                                "[Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/dataset/landsat-c2-l2).")
                    with gr.Row():
                        lon0 = gr.Number(113.80, label="Bujur min")
                        lon1 = gr.Number(114.10, label="Bujur maks")
                    with gr.Row():
                        lat0 = gr.Number(-2.60, label="Lintang min")
                        lat1 = gr.Number(-2.30, label="Lintang maks")
                    with gr.Row():
                        start = gr.Textbox("2019-09-01", label="Tanggal awal (YYYY-MM-DD)")
                        end = gr.Textbox("2019-10-31", label="Tanggal akhir")
                    max_cloud = gr.Slider(0, 100, value=60, step=5, label="Batas awan scene (%)")
                    find = gr.Button("Cari scene")
                    found = gr.Markdown()
                    scene = gr.Dropdown(label="Scene", choices=[])
                    ignore_cloud = gr.Checkbox(True, label="Keluarkan piksel awan (QA_PIXEL) dari luas terbakar")
                    run_pc = gr.Button("Ambil citra dan prediksi", variant="primary")
            with gr.Column(scale=2):
                gallery = gr.Gallery(label="Hasil", columns=2, height="auto", object_fit="contain")
                summary = gr.Markdown()
                files = gr.File(label="Unduh hasil (mask GeoTIFF, probabilitas GeoTIFF, ringkasan CSV)",
                                file_count="multiple")
        run_up.click(from_upload, [file, threshold, tta], [gallery, summary, files])
        find.click(search, [lon0, lat0, lon1, lat1, start, end, max_cloud], [scene, found])
        run_pc.click(from_planetary, [scene, lon0, lat0, lon1, lat1, threshold, tta, ignore_cloud],
                     [gallery, summary, files])
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", help="cross-validation run directory (holds fold*/checkpoints)")
    ap.add_argument("--folds", type=int, nargs="+", default=[0], help="folds of --run-dir to load (ensemble)")
    ap.add_argument("--ckpt", nargs="+", help="explicit checkpoint path(s) instead of --run-dir")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="create a temporary public Gradio link")
    a = ap.parse_args()
    ckpts = a.ckpt or (inf.find_checkpoints(a.run_dir, a.folds) if a.run_dir else None)
    if not ckpts:
        ap.error("give --run-dir or --ckpt")
    STATE["models"], STATE["device"] = inf.load_models(ckpts, a.device)
    STATE["ckpts"] = [str(c) for c in ckpts]
    print("loaded", STATE["ckpts"], "on", STATE["device"])
    build_ui().queue().launch(server_name=a.host, server_port=a.port, share=a.share)


if __name__ == "__main__":
    main()
