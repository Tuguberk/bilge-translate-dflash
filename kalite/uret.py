"""Kalite testi icin EN->TR ceviri uretimi. Kullanim: uret.py ETIKET MODEL STIL
STIL: bilge (README istemi), gemma (ayni istem, genel model), tg (translategemma'nin kendi istem bicimi).
Acgozlu (temperature 0) uretim; yarida kalirsa cikti/ETIKET.jsonl'dan devam eder."""
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from transformers import AutoTokenizer

ETIKET, MODEL, STIL = sys.argv[1:4]
K = "/w/kalite"
B = os.environ.get("B", "http://localhost:8077")
ES = int(os.environ.get("ES", "64"))
tok = AutoTokenizer.from_pretrained(MODEL)


def ornekler():
    for i, line in enumerate(open(K + "/veri/wmt18.jsonl")):
        t = json.loads(line)["translation"]
        yield {"set": "wmt18", "id": str(i), "src": t["en"], "refs": [t["tr"]]}
    for line in open(K + "/veri/eamt.jsonl"):
        r = json.loads(line)
        yield {"set": "eamt", "id": r["id"], "src": r["source"], "refs": [t["translation"] for t in r["targets"]],
               "mentions": sorted({t["mention"] for t in r["targets"]})}
    for yol in ("eng_Latn", "tur_Latn"):
        if not os.path.exists(K + "/veri/flores/devtest/%s.jsonl" % yol):
            return
    en = [json.loads(x) for x in open(K + "/veri/flores/devtest/eng_Latn.jsonl")]
    tr = {x["id"]: x["text"] for x in map(json.loads, open(K + "/veri/flores/devtest/tur_Latn.jsonl"))}
    for x in en:
        yield {"set": "flores", "id": str(x["id"]), "src": x["text"], "refs": [tr[x["id"]]]}


def istem(text):
    if STIL == "tg":
        msg = [{"role": "user", "content": [{"type": "text", "source_lang_code": "en", "target_lang_code": "tr", "text": text}]}]
    else:
        msg = [{"role": "system", "content": "You are a helpful assistant."},
               {"role": "user", "content": "Translate the following segment into Turkish, without additional explanation.\n\n" + text}]
    s = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    return tok(s, add_special_tokens=False)["input_ids"]


def cevir(o):
    body = {"model": SERVED, "prompt": istem(o["src"]), "max_tokens": 512, "temperature": 0,
            "stop_token_ids": [106, 1]}
    req = urllib.request.Request(B + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=1800))
    c = r["choices"][0]
    return dict(o, hyp=c["text"].strip(), n_tok=r["usage"]["completion_tokens"], bitis=c["finish_reason"])


def spec():
    text = urllib.request.urlopen(B + "/metrics").read().decode()
    def total(name):
        return sum(float(l.rsplit(" ", 1)[1]) for l in text.splitlines() if l.startswith(name + "{"))
    return total("vllm:spec_decode_num_draft_tokens_total"), total("vllm:spec_decode_num_accepted_tokens_total")


SERVED = json.load(urllib.request.urlopen(B + "/v1/models"))["data"][0]["id"]
os.makedirs(K + "/cikti", exist_ok=True)
yol = K + "/cikti/%s.jsonl" % ETIKET
bitmis = set()
if os.path.exists(yol):
    bitmis = {(x["set"], x["id"]) for x in map(json.loads, open(yol))}
kalan = [o for o in ornekler() if (o["set"], o["id"]) not in bitmis]
print("URET %s: %d ornek kaldi (%d bitmis), es zamanli %d" % (ETIKET, len(kalan), len(bitmis), ES), flush=True)
d0, a0 = spec()
t0, ntok = time.time(), 0
with open(yol, "a") as f, ThreadPoolExecutor(ES) as havuz:
    for i, r in enumerate(havuz.map(cevir, kalan), 1):
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        ntok += r["n_tok"]
        if i % 500 == 0:
            print("  %d/%d  %.0f tok/s" % (i, len(kalan), ntok / (time.time() - t0)), flush=True)
d1, a1 = spec()
satir = "SONUC uret %s: %d ornek, %.0f tok/s toplam" % (ETIKET, len(kalan), ntok / max(time.time() - t0, 1e-9))
if d1 > d0:
    satir += ", kabul %.1f%%" % (100 * (a1 - a0) / (d1 - d0))
print(satir, flush=True)
