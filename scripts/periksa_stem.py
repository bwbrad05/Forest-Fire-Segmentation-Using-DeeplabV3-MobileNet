"""Bukti ukuran masukan dan keluaran stem serta tahap 1-4 encoder MobileViT-XXS."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import logging

logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

import torch
from neural_net.mobilevit_backbone import MobileViTEncoder

enc = MobileViTEncoder(variant="mobilevit_xxs", in_channels=8, output_stride=16, pretrained=True)
bb = enc.backbone
print("layer pertama:", bb.stem.conv if hasattr(bb.stem, "conv") else bb.stem)
print("bentuk bobot stem [filter, kanal_masukan, k, k]:", list(bb.stem.conv.weight.shape))

shapes = {}
def hook(name):
    def f(m, i, o):
        shapes[name] = (tuple(i[0].shape), tuple(o.shape))
    return f

bb.stem.register_forward_hook(hook("stem"))
for i, s in enumerate([bb.stages_0, bb.stages_1, bb.stages_2, bb.stages_3]):
    s.register_forward_hook(hook(f"tahap {i + 1}"))

with torch.no_grad():
    bb(torch.zeros(1, 8, 512, 512))
for k, (a, b) in shapes.items():
    print(f"{k:8s} masukan {a}  keluaran {b}")
