"""Iki hazir speculators veri dizinini (prepare-data + hidden states) tek egitim dizininde birlestirir.
kullanim: birlestir.py ESKI YENI HEDEF   (dizinler: .../bilge40k, .../bilge80k-ek, .../bilge80k)

prepare-data ornekleri karistirdigi icin 80k'yi bastan hazirlamak eski hs_N dosyalarini yanlis orneklere baglar.
Bunun yerine: veri setleri uc uca eklenir (eski 0..A-1, yeni A..A+B-1), hidden state'ler sembolik baglantiyla
ayni numaralara baglanir ve sozluk eslemesi (d2t/t2d) ESKI'den kopyalanir; onceki drafter'dan devam egitimi
ayni eslemeyi gerektirir. Sonda her ornegin token'lari baglanan hs dosyasindaki token_ids ile karsilastirilir."""
import os
import shutil
import sys

from datasets import concatenate_datasets, load_from_disk
from safetensors import safe_open

ESKI, YENI, HEDEF = (p + "/data" for p in sys.argv[1:4])
a, b = load_from_disk(ESKI), load_from_disk(YENI)
print("eski %d, yeni %d ornek" % (len(a), len(b)), flush=True)
assert a.column_names == b.column_names, (a.column_names, b.column_names)
if os.path.exists(HEDEF):
    shutil.rmtree(HEDEF)
birlesik = concatenate_datasets([a, b])
birlesik.save_to_disk(HEDEF)
for f in os.listdir(ESKI):
    if f.startswith(("d2t-", "t2d-")) or f == "token_freq.pt":
        shutil.copy(os.path.join(ESKI, f), HEDEF)
        print("kopyalandi (eski esleme):", f)

hs = HEDEF + "/hidden_states"
os.makedirs(hs)
for i in range(len(a)):
    os.symlink("%s/hidden_states/hs_%d.safetensors" % (ESKI, i), "%s/hs_%d.safetensors" % (hs, i))
for j in range(len(b)):
    os.symlink("%s/hidden_states/hs_%d.safetensors" % (YENI, j), "%s/hs_%d.safetensors" % (hs, len(a) + j))

# dogrulama: tum ornekler
eksik, uyusmaz = [], []
for i in range(len(birlesik)):
    yol = "%s/hs_%d.safetensors" % (hs, i)
    if not os.path.exists(yol):
        eksik.append(i)
        continue
    r = birlesik[i]
    n = int(r["seq_len"])
    with safe_open(yol, "pt") as f:
        t = f.get_tensor("token_ids")
    if t.shape[0] != n or t.tolist() != list(r["input_ids"][:n]):
        uyusmaz.append(i)
    if i % 20000 == 0:
        print("  dogrulama %d/%d" % (i, len(birlesik)), flush=True)
print("SONUC birlestirme: %d ornek, eksik hs %d, token uyusmazligi %d" % (len(birlesik), len(eksik), len(uyusmaz)), flush=True)
if eksik[:5] or uyusmaz[:5]:
    print("ornek eksik:", eksik[:5], "ornek uyusmaz:", uyusmaz[:5])
# yeni kisimda cikarma sirasinda atlanan birkac ornek olabilir (on-missing skip); eski kisimda hic olmamali
sys.exit(1 if uyusmaz or any(i < len(a) for i in eksik) or len(eksik) > 0.001 * len(birlesik) else 0)
