"""Cikarilan son katman, norm + lm_head'den gecince modelin urettigi token'i veriyor mu?"""
import glob
import json
import os

import datasets
import torch
from safetensors import safe_open

M = os.environ.get("M", "/models/google/translategemma-27b-it")
O = os.environ.get("O", "/w/out/tg1") + "/data"
wm = json.load(open(M + "/model.safetensors.index.json"))["weight_map"]


def get(suffix):
    name = [k for k in wm if k.endswith(suffix) and "vision" not in k][0]
    with safe_open(M + "/" + wm[name], "pt") as f:
        return f.get_tensor(name).float()


emb, norm = get("embed_tokens.weight"), get("language_model.model.norm.weight" if any(k.endswith("language_model.model.norm.weight") for k in wm) else "language_model.norm.weight")
ds = datasets.concatenate_datasets([datasets.Dataset.from_file(f) for f in sorted(glob.glob(O + "/data-*.arrow"))])
hit = total = 0
for i in range(12):
    found = glob.glob(O + "/hidden_states/hs_%d.safetensors" % i)
    if not found:
        continue
    with safe_open(found[0], "pt") as h:
        tensors = {k: h.get_tensor(k) for k in h.keys()}
    if i == 0:
        print("anahtarlar:", {k: tuple(v.shape) for k, v in tensors.items()})
    states = tensors["hidden_states"]
    # sekil (token, katman, boyut): son katman model ciktisina en yakin olandir
    x = states[:, -1, :]
    x = x.float()
    ids, mask = ds[i]["input_ids"], ds[i]["loss_mask"]
    n = min(len(ids), x.shape[0]) - 1
    pos = [j for j in range(n) if mask[j + 1]]
    v = x[pos]
    v = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + norm)
    pred = (v @ emb.T).argmax(-1).tolist()
    hit += sum(p == ids[j + 1] for p, j in zip(pred, pos))
    total += len(pos)
print("SONUC dogrulama: %d/%d token eslesti (%.1f%%)" % (hit, total, 100 * hit / max(total, 1)))
