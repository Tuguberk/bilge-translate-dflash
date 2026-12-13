"""Bilge-gemma3-27b-translate icin cesitli EN->TR DFlash egitim verisi ve iki test seti.

kullanim: veri2.py MODEL_DIZINI CIKTI_DIZINI [N_EGITIM=600]
ortam:    URL=http://127.0.0.1:9292  SERVED=bilge-gemma3-27b-translate-vllm  ESZ=16  KURU=1 (yalnizca istemleri kur, ceviri yok)

Hedef metin modelin kendi greedy cevirisidir (drafter hedef modelin ciktisini taklit etmeyi ogrenir).
Paylar ornek sayisina degil kaynak token sayisina gore ayarlanir (cikti uzunlugu kaynakla orantili).
EA-MT-1375 kaynaklariyla 5 kelimelik ortak dizisi olan her aday elenir; iki test seti egitime girmez.

ciktilar: train.jsonl (input_ids, loss_mask), train-meta.jsonl, test.json (Vikipedi-60), test-eamt.json (EA-MT-100),
          test-metin.json (test kaynak metinleri)
"""
import json, os, random, re, sys, threading, time, urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import islice
from datasets import load_dataset
from transformers import AutoTokenizer

M, O = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 600
URL = os.environ.get("URL", "http://127.0.0.1:9292")
SERVED = os.environ.get("SERVED", "bilge-gemma3-27b-translate-vllm")
ESZ = int(os.environ.get("ESZ", "16"))
KURU = os.environ.get("KURU") == "1"
SEQ = 1024  # speculators --seq-length; daha uzun diziler egitimde kesilir, burada elenir
# EA-MT agirlikli (ana metrik BILGEM'in EA-MT'si); her tur en az %3 ornek (TABAN)
PAY = {"paragraf": .30, "cumle": .25, "soru": .25, "diyalog": .08, "teknik": .07, "matematik": .05}
TABAN = .03
os.makedirs(O, exist_ok=True)
tok = AutoTokenizer.from_pretrained(M)
END = tok.convert_tokens_to_ids("<end_of_turn>")
# TOHUM: ek veri uretiminde farkli secim icin (ilk 40k: 21). HARIC: onceki calismanin dizini; kaynak metinleri disarida kalir.
TOHUM = int(os.environ.get("TOHUM", "21"))
HARIC = os.environ.get("HARIC")
rng = random.Random(TOHUM)


# --- istem bicimi (Bilge README); %20 kucuk varyasyon, gercek kullanicilar sablona birebir uymaz
def mesaj(text, varyant="readme"):
    talimat = "Translate the following segment into Turkish, without additional explanation.\n\n" + text
    if varyant == "readme":
        return [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": talimat}]
    if varyant == "sistemsiz":
        return [{"role": "user", "content": talimat}]
    return [{"role": "user", "content": "Aşağıdaki metni Türkçeye çevir, açıklama ekleme.\n\n" + text}]


def istem(text, varyant="readme"):
    s = tok.apply_chat_template(mesaj(text, varyant), tokenize=False, add_generation_prompt=True)
    return tok(s, add_special_tokens=False)["input_ids"]


# --- test setleri: translategemma provasindakiyle ayni metinler, Bilge bicimiyle
simple = load_dataset("wikimedia/wikipedia", "20231101.simple", split="train")
r7 = random.Random(7)
idx7 = r7.sample(range(len(simple)), 4000)
secilen = []  # (makale, paragraf) — veri.py ile birebir ayni secim
for i in idx7:
    ps = [p.strip() for p in simple[i]["text"].split("\n") if 150 <= len(p.strip()) <= 1500]
    if ps:
        secilen.append((i, r7.choice(ps)))
    if len(secilen) == 660:
        break
test_wiki = secilen[600:]
test_makale = {i for i, _ in test_wiki}

# 2026-12-11'de bolum adi train -> validation oldu; icerik ve sira ayni (dogrulandi). Commit sabit.
eamt = load_dataset("BILGEM-AI/EA-MT-Benchmark-1375", split="validation", revision="b6a8d5ee58118ba88564371b62e4c2d5a057829c")
eamt_sec = random.Random(11).sample(range(len(eamt)), 100)
json.dump([istem(t) for _, t in test_wiki], open(O + "/test.json", "w"))
json.dump([istem(eamt[i]["source"]) for i in eamt_sec], open(O + "/test-eamt.json", "w"))
json.dump({"wiki": [t for _, t in test_wiki], "eamt": [eamt[i]["source"] for i in eamt_sec]},
          open(O + "/test-metin.json", "w"), ensure_ascii=False, indent=1)
print("test: Vikipedi %d, EA-MT %d istem" % (len(test_wiki), len(eamt_sec)), flush=True)


# --- sizinti onleme: EA-MT kaynaklarinin ozel isim (cumle basi olmayan buyuk harfli kelime) iceren 5'li dizileri.
# "what is the name of" gibi genel kaliplar elenmez; birebir ayni cumleler her durumda elenir.
def kelimeler(t):
    return re.findall(r"\w+", t.lower())


def dizi5(t):
    w = kelimeler(t)
    return {tuple(w[i:i + 5]) for i in range(len(w) - 4)}


def varlik_dizi5(t):
    w, isim, bas = [], [], True
    for p in re.findall(r"\w+|[.!?]", t):
        if p in ".!?":
            bas = True; continue
        w.append(p.lower()); isim.append(p[0].isupper() and not bas); bas = False
    return {tuple(w[i:i + 5]) for i in range(len(w) - 4) if any(isim[i:i + 5])}


YASAK = set().union(*(varlik_dizi5(s) for s in eamt["source"]))
YASAK_TAM = {" ".join(kelimeler(s)) for s in eamt["source"]} | {" ".join(kelimeler(t)) for _, t in test_wiki}
# TEST_KAYNAK: cok turlu testi onceki calismadan tasi (havuz N'ye bagli; yeniden uretilirse test degisir) ve metinlerini disla
TEST_KAYNAK = os.environ.get("TEST_KAYNAK")
if TEST_KAYNAK:
    import shutil
    for f in ("test-cokturlu.json", "test-cokturlu-metin.json"):
        shutil.copy(TEST_KAYNAK + "/" + f, O + "/" + f)
    for r in json.load(open(O + "/test-cokturlu-metin.json")):
        YASAK_TAM |= {" ".join(kelimeler(r["tur1"])), " ".join(kelimeler(r["tur2"]))}
    print("test: cok turlu test %s'dan tasindi, metinleri disarida" % TEST_KAYNAK, flush=True)
if HARIC:
    onceki = {" ".join(kelimeler(json.loads(s)["metin"])) for s in open(HARIC + "/ceviri-ham.jsonl")}
    YASAK_TAM |= onceki
    print("haric: %s'daki %d kaynak metin disarida" % (HARIC, len(onceki)), flush=True)
elenen = Counter()


def temiz(kat, t):
    if " ".join(kelimeler(t)) in YASAK_TAM or dizi5(t) & YASAK:
        elenen[kat] += 1
        return False
    return True


# --- aday havuzlari (gerekenden fazla toplanir, sonra paya gore secilir)
HAVUZ = 4 * N
havuz = defaultdict(list)
CUMLE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def wiki_ekle(makale_metni, kaynak):
    ps = [p.strip() for p in makale_metni.split("\n") if 150 <= len(p.strip()) <= 1500]
    if not ps:
        return
    p = rng.choice(ps)
    if rng.random() < .5:
        if temiz("paragraf", p):
            havuz["paragraf"].append((p, kaynak))
    else:
        cs = [c for c in CUMLE.split(p) if 40 <= len(c) <= 300]
        if cs:
            c = rng.choice(cs)
            if temiz("cumle", c):
                havuz["cumle"].append((c, kaynak))


# Simple English Wikipedia: test makaleleri ve translategemma egitim makaleleri disindan
eski = {i for i, _ in secilen}
for i in rng.sample(range(len(simple)), min(6 * N, len(simple))):
    if i not in eski:
        wiki_ekle(simple[i]["text"], "simplewiki")
# Ingilizce Vikipedi (akisla; daha zor ve uzun cumleler)
en = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True).shuffle(seed=TOHUM, buffer_size=2000)
for ex in islice(en, 6 * N):
    wiki_ekle(ex["text"], "enwiki")

tq = load_dataset("mandarjoshi/trivia_qa", "unfiltered.nocontext", split="train", streaming=True).shuffle(seed=TOHUM, buffer_size=20000)
for ex in tq:
    q = ex["question"].strip()
    if 20 <= len(q) <= 300 and temiz("soru", q):
        havuz["soru"].append((q, "triviaqa"))
    if len(havuz["soru"]) >= HAVUZ:
        break

oa = load_dataset("OpenAssistant/oasst1", split="train")
for ex in oa.shuffle(seed=TOHUM):
    t = ex["text"].strip()
    if ex["lang"] != "en" or ex["deleted"] or "```" in t:
        continue
    if ex["role"] == "prompter" and 20 <= len(t) <= 800 and temiz("diyalog", t):
        havuz["diyalog"].append((t, "oasst1"))
    elif ex["role"] == "assistant" and ex["rank"] == 0:
        # tek paragraf (200-600 karakter): taban yuzunden uzun metnin token payi sismesin
        ps = [p.strip() for p in t.split("\n") if 200 <= len(p.strip()) <= 600]
        if ps:
            p = rng.choice(ps)
            if temiz("teknik", p):
                havuz["teknik"].append((p, "oasst1"))

for ex in load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=TOHUM):
    if temiz("matematik", ex["question"]):
        havuz["matematik"].append((ex["question"].strip(), "gsm8k"))

# --- token payina gore adet: adet_k ~ pay_k / ortalama_token_k
ort = {}
for k, v in havuz.items():
    rng.shuffle(v)
    ort[k] = sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t, _ in v[:200]) / min(len(v), 200)
z = sum(PAY[k] / ort[k] for k in PAY)
taban = round(TABAN * N)
F = {k for k in PAY if N * PAY[k] / ort[k] / z < taban}  # tabana takilan turler
zr = sum(PAY[k] / ort[k] for k in PAY if k not in F)  # kalanlar aralarindaki oranlari koruyarak N'yi tamamlar
adet = {k: taban if k in F else round((N - taban * len(F)) * PAY[k] / ort[k] / zr) for k in PAY}
tok_top = sum(adet[k] * ort[k] for k in PAY)
print("tahmini token paylari:", {k: round(100 * adet[k] * ort[k] / tok_top) for k in PAY})
for k in PAY:
    print("%-9s havuz %5d, ort. kaynak %4.0f tok, secilen %4d, EA-MT nedeniyle elenen %d" % (k, len(havuz[k]), ort[k], adet[k], elenen[k]))
    assert len(havuz[k]) >= adet[k], "havuz yetersiz: " + k

ornekler = []
for k in PAY:
    for t, kaynak in havuz[k][:adet[k]]:
        r = rng.random()
        v = "readme" if r < .8 else ("sistemsiz" if r < .9 else "turkce")
        ornekler.append({"kat": k, "kaynak": kaynak, "varyant": v, "metin": t, "ids": istem(t, v)})
rng.shuffle(ornekler)
# cok turlu test (egitime girmez): 1. tur paragraf, 2. tur cumle ya da soru; havuzun secilmeyen kismindan
COK = 20
cok = [(havuz["paragraf"][adet["paragraf"] + i][0],
        havuz["cumle" if i % 2 else "soru"][adet["cumle" if i % 2 else "soru"] + i // 2][0]) for i in range(COK)]
if KURU:
    for k in PAY:
        e = next(x for x in ornekler if x["kat"] == k)
        print("ORNEK %-9s %s" % (k, e["metin"][:160].replace("\n", " ")))
    print("KURU: ceviri yapilmadi, %d istem hazir" % len(ornekler))
    sys.exit(0)


# --- ceviri (llama-swap veya dogrudan vLLM; /v1/completions token kimlikleriyle)
def cevir(ids):
    body = {"model": SERVED, "prompt": ids, "max_tokens": SEQ, "temperature": 0,
            "stop_token_ids": [END, tok.eos_token_id], "return_token_ids": True}
    req = urllib.request.Request(URL + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    c = json.load(urllib.request.urlopen(req, timeout=3600))["choices"][0]
    ids_out = c.get("token_ids") or tok(c["text"], add_special_tokens=False)["input_ids"]
    return ids_out, c["text"], c["finish_reason"]


cevir(istem("Hello."))  # model yuklensin, sure olcumune karismasin

# Kaldigi yerden devam: her biten ceviri hemen ceviri-ham.jsonl'a yazilir; yeniden calisinca bitenler atlanir.
# Secim tohumlarla belirlendigi icin ayni N ile istemler ayni olur; metin eslesmesi yine de kontrol edilir.
HAM = O + "/ceviri-ham.jsonl"
bitti = {}
if os.path.exists(HAM):
    for satir in open(HAM):
        try:
            r = json.loads(satir)
        except json.JSONDecodeError:
            continue  # yarim kalmis son satir
        bitti[r["i"]] = r
    for i, r in bitti.items():
        assert i < len(ornekler) and ornekler[i]["metin"] == r["metin"], "ceviri-ham.jsonl baska bir secime ait; N veya tohum degismis"
    print("devam: %d/%d ceviri daha once bitmis" % (len(bitti), len(ornekler)), flush=True)
kilit = threading.Lock()
kalan = [i for i in range(len(ornekler)) if i not in bitti]
t0 = time.time()
with open(HAM, "a") as fh, ThreadPoolExecutor(ESZ) as ex:
    isler = {ex.submit(cevir, ornekler[i]["ids"]): i for i in kalan}
    for n, fut in enumerate(as_completed(isler), 1):
        i = isler[fut]
        gen, text, why = fut.result()
        r = {"i": i, "metin": ornekler[i]["metin"], "gen": gen, "text": text, "why": why}
        with kilit:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n"); fh.flush()
        bitti[i] = r
        if n % 200 == 0:
            print("  %d/%d, %.0f sn" % (len(bitti), len(ornekler), time.time() - t0), flush=True)
sonuc = [(bitti[i]["gen"], bitti[i]["text"], bitti[i]["why"]) for i in range(len(ornekler))]
sn = time.time() - t0
yeni = sum(len(bitti[i]["gen"]) for i in kalan)
print("SONUC ceviri: %d ornek (%d yeni), %d yeni cikti token, %.0f sn, %.0f tok/s" % (len(sonuc), len(kalan), yeni, sn, yeni / max(sn, 1)), flush=True)

# cok turlu test istemleri: 1. turun cevabi modelin kendi cevirisi (TEST_KAYNAK varsa onceki calismadan tasindi)
if not TEST_KAYNAK:
    birinci = [cevir(istem(a))[1].strip() for a, _ in cok]
    talimat = "Translate the following segment into Turkish, without additional explanation.\n\n"
    cok_ids = []
    for (a, b), c in zip(cok, birinci):
        m = [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": talimat + a},
             {"role": "assistant", "content": c}, {"role": "user", "content": talimat + b}]
        cok_ids.append(tok(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"])
    json.dump(cok_ids, open(O + "/test-cokturlu.json", "w"))
    # sonraki buyuk uretimde TEST_KAYNAK ile tasinir ve bu metinler egitimden haric tutulur
    json.dump([{"tur1": a, "tur1_ceviri": c, "tur2": b} for (a, b), c in zip(cok, birinci)],
              open(O + "/test-cokturlu-metin.json", "w"), ensure_ascii=False, indent=1)
    print("test: cok turlu %d istem" % len(cok_ids), flush=True)

stat = defaultdict(lambda: [0, 0, []])
atilan = Counter()
with open(O + "/train.jsonl", "w") as f, open(O + "/train-meta.jsonl", "w") as fm:
    for o, (gen, text, why) in zip(ornekler, sonuc):
        if why != "stop" or not gen:
            atilan["bitmedi"] += 1; continue
        gen = gen if gen[-1] == END else gen + [END]
        if len(o["ids"]) + len(gen) > SEQ:
            atilan["uzun"] += 1; continue
        f.write(json.dumps({"input_ids": o["ids"] + gen, "loss_mask": [0] * len(o["ids"]) + [1] * len(gen)}) + "\n")
        fm.write(json.dumps({k: o[k] for k in ("kat", "kaynak", "varyant", "metin")} | {"ceviri": text, "n_cikti": len(gen)}, ensure_ascii=False) + "\n")
        s = stat[o["kat"]]; s[0] += 1; s[1] += len(gen); s[2].append(len(gen))
top = sum(s[1] for s in stat.values())
print("SONUC egitime giren %d, atilan %s" % (sum(s[0] for s in stat.values()), dict(atilan)))
for k in PAY:
    s = stat[k]
    if s[0]:
        print("SONUC %-9s %4d ornek, cikti tokeninin %%%2.0f'i (hedef %%%2.0f), medyan %d tok" % (k, s[0], 100 * s[1] / top, 100 * PAY[k], sorted(s[2])[len(s[2]) // 2]))
