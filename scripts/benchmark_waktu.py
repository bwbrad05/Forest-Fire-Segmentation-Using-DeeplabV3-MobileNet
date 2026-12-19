"""Parameter, GFLOPs, and inference time per 512x512x8 image for several model configurations.

Protocol (same as the efficiency table in the thesis):
  GPU: batch 1, fp32, 30 warm-up runs, median of 200 runs, measured twice.
  CPU: batch 1, fp32, 4 threads, 5 warm-up runs, median of 30 runs.

Run it while no training is using the GPU:
  python scripts/benchmark_waktu.py
  python scripts/benchmark_waktu.py --tanpa-cpu      # GPU only
"""
import argparse
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from neural_net.deeplabv3plus_mobilevit import DeepLabV3PlusMobileViT as M
from utils.efficiency import compute_gflops

KONFIGURASI = {
    "model_dasar": dict(),
    "model_cbam": dict(attention="cbam"),
    "cbam_kan_grid5": dict(attention="cbam", aspp_kan=True, kan_grid_size=5),
    "cbam_kan_grid3": dict(attention="cbam", aspp_kan=True, kan_grid_size=3),
}


def buat(kw):
    return M(backbone="mobilevit_xxs", in_channels=8, encoder_weights=None, **kw).eval()


def waktu_gpu(m, n=200, warm=30):
    m = m.cuda()
    x = torch.randn(1, 8, 512, 512, device="cuda")
    ts = []
    with torch.no_grad():
        for _ in range(warm):
            m(x)
        torch.cuda.synchronize()
        for _ in range(n):
            t = time.perf_counter()
            m(x)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t) * 1000)
    return st.median(ts)


def waktu_cpu(m, n=30, warm=5):
    torch.set_num_threads(4)
    m = m.cpu()
    x = torch.randn(1, 8, 512, 512)
    ts = []
    with torch.no_grad():
        for _ in range(warm):
            m(x)
        for _ in range(n):
            t = time.perf_counter()
            m(x)
            ts.append((time.perf_counter() - t) * 1000)
    return st.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tanpa-cpu", action="store_true")
    ap.add_argument("--tanpa-gpu", action="store_true")
    ap.add_argument("--hanya", nargs="*", default=None, help="nama konfigurasi tertentu saja")
    a = ap.parse_args()
    pakai_gpu = torch.cuda.is_available() and not a.tanpa_gpu
    if pakai_gpu:
        print("GPU:", torch.cuda.get_device_name(0))
    for nama, kw in KONFIGURASI.items():
        if a.hanya and nama not in a.hanya:
            continue
        m = buat(kw)
        n_param = sum(p.numel() for p in m.parameters())
        gflops = compute_gflops(m, (1, 8, 512, 512))
        baris = f"{nama:16s} param {n_param:>10,d}  GFLOPs {gflops:6.2f}"
        if pakai_gpu:
            g = [waktu_gpu(buat(kw)) for _ in range(2)]
            baris += f"  GPU {g[0]:.2f} / {g[1]:.2f} ms (rata-rata {sum(g) / 2:.2f})"
            torch.cuda.empty_cache()
        if not a.tanpa_cpu:
            baris += f"  CPU {waktu_cpu(buat(kw)):.1f} ms"
        print(baris, flush=True)


if __name__ == "__main__":
    main()
