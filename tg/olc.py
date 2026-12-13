"""Egitimde gorulmeyen paragraflarla cevirinin hizi (tek istek ve toplu), DFlash kabul orani, cikti ayniligi."""
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

B = "http://localhost:8077"
O = os.environ.get("O", "/w/out/tg1")
TAG = sys.argv[1]
M = json.load(urllib.request.urlopen(B + "/v1/models"))["data"][0]["id"]
PROMPTS = json.load(open(O + "/" + os.environ.get("TEST", "test.json")))
END = 106  # <end_of_turn>


def run(ids):
    body = {"model": M, "prompt": ids, "max_tokens": 700, "temperature": 0,
            "stop_token_ids": [END, 1], "return_token_ids": True}
    request = urllib.request.Request(B + "/v1/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    start = time.time()
    r = json.load(urllib.request.urlopen(request, timeout=900))
    return r["usage"]["completion_tokens"], time.time() - start, r["choices"][0]["text"]


def spec():
    text = urllib.request.urlopen(B + "/metrics").read().decode()

    def total(name):
        return sum(float(line.rsplit(" ", 1)[1]) for line in text.splitlines() if line.startswith(name + "{"))

    return total("vllm:spec_decode_num_draft_tokens_total"), total("vllm:spec_decode_num_accepted_tokens_total")


for p in PROMPTS[:4]:
    run(p)
d0, a0 = spec()
single = [run(p) for p in PROMPTS]
d1, a1 = spec()
tokens, secs = sum(s[0] for s in single), sum(s[1] for s in single)
line = "SONUC %-6s tek istek: %6.1f tok/s, istek basi %.2f sn" % (TAG, tokens / secs, secs / len(single))
if d1 > d0:
    line += ", kabul %.1f%%" % (100 * (a1 - a0) / (d1 - d0))
print(line, flush=True)
for concurrency in (16,):
    start = time.time()
    with ThreadPoolExecutor(concurrency) as pool:
        batch = list(pool.map(run, PROMPTS * 2))
    print("SONUC %-6s %d es zamanli: %6.1f tok/s toplam" % (TAG, concurrency, sum(x[0] for x in batch) / (time.time() - start)))
json.dump([s[2] for s in single], open(O + "/cikti-%s.json" % TAG, "w"), ensure_ascii=False)
