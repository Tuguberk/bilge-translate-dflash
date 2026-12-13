"""llama-server (DFlash) hiz olcumu: vLLM olcumleriyle ayni istemler (token id), tek istek ve 16 es zamanli."""
import json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
B = os.environ.get("B", "http://127.0.0.1:8078")
O = "/srv/gx10-data/dflash-prova/out/bilge80k"
TAG = sys.argv[1]

def post(path, body):
    r = urllib.request.Request(B + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=900))

def run(ids):
    t = time.time()
    r = post("/completion", {"prompt": ids, "n_predict": 700, "temperature": 0, "cache_prompt": False})
    tm = r.get("timings", {})
    return tm.get("predicted_n", 0), time.time() - t, r["content"], tm.get("draft_n", 0), tm.get("draft_n_accepted", 0)

if TAG == "tok":
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/models/BILGEM-AI/Bilge-gemma3-27b-translate")
    metin = json.load(open(O + "/test-metin.json"))
    ornek = metin["wiki"][:30] + metin["eamt"][:30] + ["Şam'daki Emevi Camii dünyanın en büyük camilerinden biridir.", "İstanbul'un 1453'te fethi; ğüşıöç ĞÜŞİÖÇ — “tırnak” 3,5 km²"]
    esit = 0
    for s in ornek:
        a = tok(s, add_special_tokens=False)["input_ids"]
        b = post("/tokenize", {"content": s, "add_special": False})["tokens"]
        esit += a == b
        if a != b: print("FARK:", s[:60], a[:12], b[:12])
    print("SONUC tokenizer birebir ayni: %d/%d" % (esit, len(ornek)))
    sys.exit()

ref = {}
for t, f in (("wiki", "test.json"), ("eamt", "test-eamt.json"), ("cok", "test-cokturlu.json")):
    P = json.load(open(O + "/" + f))
    for p in P[:2]: run(p)
    single = [run(p) for p in P]
    n, s = sum(x[0] for x in single), sum(x[1] for x in single)
    d, a = sum(x[3] for x in single), sum(x[4] for x in single)
    line = "SONUC %s-%s tek istek: %6.1f tok/s, istek basi %.2f sn" % (TAG, t, n / s, s / len(single))
    if d: line += ", kabul %.1f%%" % (100 * a / d)
    taban = json.load(open(O + "/cikti-taban-%s.json" % t))
    line += ", vLLM BF16 taban ile ayni %d/%d" % (sum(x[2] == y for x, y in zip(single, taban)), len(taban))
    print(line, flush=True)
    if os.environ.get("ESZ"):
        st = time.time()
        with ThreadPoolExecutor(16) as pool:
            batch = list(pool.map(run, P * 2))
        print("SONUC %s-%s 16 es zamanli: %6.1f tok/s toplam" % (TAG, t, sum(x[0] for x in batch) / (time.time() - st)), flush=True)
    json.dump([x[2] for x in single], open("/srv/gx10-data/dflash-prova/gguf/cikti-%s-%s.json" % (TAG, t), "w"), ensure_ascii=False)
