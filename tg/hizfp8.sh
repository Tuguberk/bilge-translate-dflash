#!/bin/bash
# 80k drafter icin hiz ve FP8 zinciri (kaldigi yerden devam eder, isaretler $O/.adim-*):
#  1) BF16 hedef, num_speculative_tokens 3..6 (7 zaten olculdu: dflash-e1)
#  2) FP8 hedef (vLLM aninda nicemleme) taban
#  3) FP8 hedef + DFlash: K=7 ve BF16'da en iyi cikan K
#  4) Kalite: FP8 taban ve FP8+DFlash (en iyi K) ile 5387 cumle, sonra skor.py
# kullanim (container icinde): bash /w/tg/hizfp8.sh
set -uo pipefail
export M=/models/BILGEM-AI/Bilge-gemma3-27b-translate
export O=/w/out/bilge80k
CKPT=$O/checkpoints/0
R=$O/hiz-sonuc.txt
. /w/tg/ortak.sh
adim() { [ -f $O/.adim-$1 ]; }
bitir() { touch $O/.adim-$1; echo "=== $1 BITTI $(date)"; }
dur() { echo "!!! HATA: $*  ($(date))"; exit 1; }
spec() { echo "{\"method\":\"dflash\",\"model\":\"$CKPT\",\"num_speculative_tokens\":$1}"; }

calisan=$(curl -s http://127.0.0.1:9292/running | /opt/spec/bin/python -c 'import json,sys; print(" ".join(r["model"] for r in json.load(sys.stdin)["running"]))')
[ -n "$calisan" ] && dur "llama-swap'te model calisiyor: $calisan (once bosaltilmali)"

# 7 icin onceki olcumu sonuc dosyasina tasi (dflash-e1 = checkpoints/0, K=7)
[ -f $R ] || grep -ah "^SONUC dflash-e1-" /w/out/bilge80k-zincir.log | sed 's/dflash-e1-/bf16-k7-/' > $R

olc() { # etiket, sonra vllm argumanlari
  local tag=$1; shift
  adim olc-$tag && return 0
  echo "=== olcum $tag $(date)"
  if ! sunucu serve-$tag.log vllm serve $M "$@" --port 8077 --gpu-memory-utilization 0.7 --max-model-len 2048 --limit-mm-per-prompt '{"image":0}'; then
    echo "!!! $tag sunucusu acilmadi, atlaniyor"; return 0
  fi
  for t in wiki:test.json eamt:test-eamt.json cok:test-cokturlu.json; do
    TEST=${t#*:} /opt/spec/bin/python /w/tg/olc.py $tag-${t%%:*} 2>&1 | tee -a $R || { kapat; dur "olc.py $tag ${t%%:*}"; }
  done
  kapat
  bitir olc-$tag
}

# 1) BF16, K taramasi
for K in 3 4 5 6; do
  olc bf16-k$K --speculative-config "$(spec $K)" --max-num-batched-tokens 4096
done

# En iyi K: uc setin tek istek tok/s geometrik ortalamasi
EN_IYI=$(/opt/spec/bin/python - $R <<'E'
import re, sys, math, collections
h = collections.defaultdict(dict)
for l in open(sys.argv[1]):
    m = re.match(r"SONUC bf16-k(\d+)-(\w+) tek istek:\s+([\d.]+)", l)
    if m: h[int(m[1])][m[2]] = float(m[3])
puan = {k: math.exp(sum(map(math.log, v.values())) / len(v)) for k, v in h.items() if len(v) == 3}
for k in sorted(puan): print("K=%d tek istek geo. ort. %.2f tok/s" % (k, puan[k]), file=sys.stderr)
print(max(puan, key=puan.get))
E
)
EN_IYI=${EN_IYI:-7}
echo "=== BF16'da en iyi K: $EN_IYI"

# 2-3) FP8
olc fp8-taban --quantization fp8
olc fp8-k7 --quantization fp8 --speculative-config "$(spec 7)" --max-num-batched-tokens 4096
[ "$EN_IYI" != 7 ] && olc fp8-k$EN_IYI --quantization fp8 --speculative-config "$(spec $EN_IYI)" --max-num-batched-tokens 4096

# 4) Kalite (FP8'de en iyi K'yi tekrar sec: fp8 olcumlerinden)
K_FP8=$(/opt/spec/bin/python - $R $EN_IYI <<'E'
import re, sys, math, collections
h = collections.defaultdict(dict)
for l in open(sys.argv[1]):
    m = re.match(r"SONUC fp8-k(\d+)-(\w+) tek istek:\s+([\d.]+)", l)
    if m: h[int(m[1])][m[2]] = float(m[3])
puan = {k: math.exp(sum(map(math.log, v.values())) / len(v)) for k, v in h.items() if len(v) == 3}
print(max(puan, key=puan.get) if puan else sys.argv[2])
E
)
K_FP8=${K_FP8:-$EN_IYI}
echo "=== FP8'de en iyi K: $K_FP8"
kal() { # etiket, vllm argumanlari
  local e=$1; shift
  adim kalite-$e && return 0
  echo "=== kalite uret $e $(date)"
  sunucu serve-kalite-$e.log vllm serve $M "$@" --port 8077 --gpu-memory-utilization 0.8 --max-model-len 2048 --max-num-seqs 64 --limit-mm-per-prompt '{"image":0}' || dur "kalite sunucusu $e"
  /w/kalite/venv/bin/python /w/kalite/uret.py $e $M bilge || { kapat; dur "uret.py $e"; }
  kapat
  bitir kalite-$e
}
kal bilge-taban-fp8 --quantization fp8
kal bilge-dflash80k-fp8 --quantization fp8 --speculative-config "$(spec $K_FP8)" --max-num-batched-tokens 4096

echo "=== skor $(date)"
( unset HF_HOME; export HOME=/w/hf HF_HUB_OFFLINE=1
  /w/kalite/venv/bin/python /w/kalite/skor.py 2>&1 | grep -E "^(COMET|kosu|bilge|AYNILIK)|Error|error" ) || echo "!!! skor.py calismadi"
echo; echo "=== HIZ OZETI"; cat $R
echo "##### HIZ-FP8 BITTI $(date)"
