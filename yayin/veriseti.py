import json, collections, pyarrow as pa, pyarrow.parquet as pq
V = {"readme": "standard", "sistemsiz": "no_system", "turkce": "turkish_instruction"}
LIS = {"enwiki": "CC-BY-SA-4.0", "simplewiki": "CC-BY-SA-4.0", "triviaqa": "Apache-2.0", "oasst1": "Apache-2.0", "gsm8k": "MIT"}
KAT = {"paragraf": "paragraph", "cumle": "sentence", "soru": "question", "diyalog": "dialogue", "teknik": "assistant_answer", "matematik": "math"}
rows, gorulen = [], set()
for tur, d in ((1, "/w/out/bilge40k"), (2, "/w/out/bilge80k-ek")):
    for n, l in enumerate(open(d + "/train-meta.jsonl")):
        j = json.loads(l)
        if j["metin"] in gorulen:
            continue  # Vikipedi kalip cumleleri; ilk gecis tutulur
        gorulen.add(j["metin"])
        rows.append({"id": "r%d-%05d" % (tur, n), "source": j["kaynak"], "source_license": LIS[j["kaynak"]],
                     "category": KAT[j["kat"]], "prompt_variant": V[j["varyant"]], "en": j["metin"], "tr": j["ceviri"],
                     "tr_tokens": j["n_cikti"], "round": tur})
assert len({r["en"] for r in rows}) == len(rows), "tekrar var"
pq.write_table(pa.Table.from_pylist(rows), "/w/yayin/Tuguberk-EN-TR-Translation-Distill-Bilge-gemma3-27b-80k/data/train.parquet", compression="zstd")
print(len(rows))
for k in ("source", "category", "prompt_variant", "round"):
    print(k, collections.Counter(r[k] for r in rows).most_common())
import statistics as s
print("en karakter ort/medyan", round(s.mean(len(r["en"]) for r in rows)), s.median(len(r["en"]) for r in rows))
print("tr token toplam", sum(r["tr_tokens"] for r in rows), "ort", round(s.mean(r["tr_tokens"] for r in rows),1))
c = collections.defaultdict(lambda: [0, 0])
for r in rows: c[r["category"]][0] += 1; c[r["category"]][1] += r["tr_tokens"]
print({k: (v[0], v[1]) for k, v in c.items()})
