"""cikti/*.jsonl icin BLEU, chrF (sacrebleu), COMET-22 (Unbabel/wmt22-comet-da), EA-MT icin M-ETA ve
ayni modelin kosulari arasinda birebir ayni cikti sayilari. Sonuc: skor.json ve ekrana tablo.
EA-MT'de birden cok referans var: BLEU/chrF hepsini kullanir, COMET her referansa karsi skorlanip en yuksegi alinir."""
import glob
import json
import os

import sacrebleu

K = "/w/kalite"
kosular = {os.path.basename(p)[:-6]: [json.loads(l) for l in open(p)] for p in sorted(glob.glob(K + "/cikti/*.jsonl"))}


def tr_kucuk(s):
    return s.replace("I", "ı").replace("İ", "i").lower()


def meta(rows):
    return 100 * sum(any(tr_kucuk(m) in tr_kucuk(r["hyp"]) for m in r["mentions"]) for r in rows) / len(rows)


# COMET: tum (kaynak, ceviri, referans) uclulerini tek seferde skorla, onbellekle
onbellek_yol = K + "/comet-onbellek.json"
onbellek = json.load(open(onbellek_yol)) if os.path.exists(onbellek_yol) else {}
anahtar = lambda s, h, r: json.dumps([s, h, r], ensure_ascii=False)
gerekli = {}
for rows in kosular.values():
    for r in rows:
        for ref in r["refs"]:
            k = anahtar(r["src"], r["hyp"], ref)
            if k not in onbellek:
                gerekli[k] = {"src": r["src"], "mt": r["hyp"], "ref": ref}
if gerekli:
    from comet import load_from_checkpoint
    model = load_from_checkpoint(glob.glob(K + "/hf/models--Unbabel--wmt22-comet-da/snapshots/*/checkpoints/model.ckpt")[0])
    anahtarlar = list(gerekli)
    print("COMET: %d yeni uclu skorlaniyor" % len(anahtarlar), flush=True)
    skorlar = model.predict([gerekli[k] for k in anahtarlar], batch_size=64, gpus=1, progress_bar=False,
                           num_workers=0).scores  # num_workers=0: Python 3.14 forkserver ile alt surecler cokuyor
    onbellek.update(zip(anahtarlar, skorlar))
    json.dump(onbellek, open(onbellek_yol, "w"))

sonuc = {}
for etiket, rows in kosular.items():
    for set_ in sorted({r["set"] for r in rows}):
        rs = [r for r in rows if r["set"] == set_]
        nref = max(len(r["refs"]) for r in rs)
        refs = [[r["refs"][min(j, len(r["refs"]) - 1)] for r in rs] for j in range(nref)]
        hyps = [r["hyp"] for r in rs]
        comet = sum(max(onbellek[anahtar(r["src"], r["hyp"], ref)] for ref in r["refs"]) for r in rs) / len(rs)
        d = {"n": len(rs), "BLEU": sacrebleu.corpus_bleu(hyps, refs).score,
             "chrF": sacrebleu.corpus_chrf(hyps, refs).score, "COMET": 100 * comet,
             "bitmedi": sum(r["bitis"] != "stop" for r in rs)}
        if set_ == "eamt":
            d["M-ETA"] = meta(rs)
        sonuc["%s/%s" % (etiket, set_)] = d

print("\n%-22s %-7s %5s %6s %6s %6s %6s %4s" % ("kosu", "set", "n", "BLEU", "chrF", "COMET", "M-ETA", "bitm"))
for k, d in sonuc.items():
    e, s = k.split("/")
    print("%-22s %-7s %5d %6.2f %6.2f %6.2f %6s %4d" % (e, s, d["n"], d["BLEU"], d["chrF"], d["COMET"],
          "%.2f" % d["M-ETA"] if "M-ETA" in d else "-", d["bitmedi"]))

# Kayipsizlik: ayni modelin kosulari arasinda birebir ayni cikti ve farkli olanlarda COMET farki
print()
ciftler = [("bilge-taban", "bilge-taban2"), ("bilge-taban", "bilge-dflash"), ("bilge-taban2", "bilge-dflash"),
          ("bilge-taban", "bilge-dflash80k"), ("bilge-taban2", "bilge-dflash80k"), ("bilge-dflash", "bilge-dflash80k"),
          ("bilge-taban", "bilge-taban-fp8"), ("bilge-taban-fp8", "bilge-dflash80k-fp8"),
          ("bilge-taban", "bilge-llamacpp-q8-taban"), ("bilge-llamacpp-q8-taban", "bilge-llamacpp-q8-dflash")]
for a, b in ciftler:
    if a not in kosular or b not in kosular:
        continue
    ha = {(r["set"], r["id"]): r for r in kosular[a]}
    for set_ in sorted({r["set"] for r in kosular[b]}):
        rb = [r for r in kosular[b] if r["set"] == set_ and (set_, r["id"]) in ha]
        farkli = [r for r in rb if r["hyp"] != ha[(set_, r["id"])]["hyp"]]
        def c(r):
            return max(onbellek[anahtar(r["src"], r["hyp"], ref)] for ref in r["refs"])
        dc = sum(c(r) - c(ha[(set_, r["id"])]) for r in farkli) / max(len(farkli), 1)
        print("AYNILIK %-13s vs %-13s %-7s birebir ayni %4d/%4d, farkli olanlarda ort. COMET farki (b-a) %+.3f" %
              (a, b, set_, len(rb) - len(farkli), len(rb), 100 * dc))
        sonuc["aynilik/%s-%s/%s" % (a, b, set_)] = {"ayni": len(rb) - len(farkli), "n": len(rb), "comet_farki": 100 * dc}
json.dump(sonuc, open(K + "/skor.json", "w"), ensure_ascii=False, indent=1)
