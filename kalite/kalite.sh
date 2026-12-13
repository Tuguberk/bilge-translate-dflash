#!/bin/bash
# Kalite testi zinciri: her model icin vLLM sunucusu ac, uret.py ile cevir, kapat; sonunda skor.py.
# translategemma ve gemma3-it yalnizca DIGER=1 verilirse kosar.
# Isaretler /w/kalite/.adim-*; yarida kalirsa tekrar calistirmak kaldigi yerden devam eder.
K=/w/kalite
O=$K/log
export HF_HOME=/w/hf
mkdir -p $O
. /w/tg/ortak.sh   # sunucu() ve kapat(); O ve M'yi kendisi ayarlamaz cunku yukarida verildi
O=$K/log
adim() { [ -f $K/.adim-$1 ]; }
bitir() { touch $K/.adim-$1; echo "=== $1 BITTI $(date)"; }
dur() { echo "!!! HATA: $*  ($(date))"; exit 1; }

calisan=$(curl -s http://127.0.0.1:9292/running | /opt/spec/bin/python -c 'import json,sys; print(" ".join(r["model"] for r in json.load(sys.stdin)["running"]))')
[ -n "$calisan" ] && dur "llama-swap'te model calisiyor: $calisan (once bosaltilmali)"

BILGE=/models/BILGEM-AI/Bilge-gemma3-27b-translate
DRAFTER=/w/out/bilge40k/checkpoints/2
DRAFTER80=/w/out/bilge80k/checkpoints/0   # 80k devam egitimi, 1. epoch (en dusuk val kaybi)
ORTAK=(--port 8077 --gpu-memory-utilization 0.8 --max-model-len 2048 --max-num-seqs 64 --limit-mm-per-prompt '{"image":0}')

kos() { # etiket model stil [ek vllm argumanlari]
  local e=$1 m=$2 s=$3; shift 3
  adim uret-$e && return 0
  echo "=== uret $e $(date)"
  sunucu serve-$e.log vllm serve $m "${ORTAK[@]}" "$@" || dur "sunucu $e"
  /w/kalite/venv/bin/python $K/uret.py $e $m $s || { kapat; dur "uret.py $e"; }
  kapat
  bitir uret-$e
}

kos bilge-taban  $BILGE bilge
kos bilge-dflash $BILGE bilge --speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFTER\",\"num_speculative_tokens\":7}" --max-num-batched-tokens 4096
kos bilge-taban2 $BILGE bilge
kos bilge-dflash80k $BILGE bilge --speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFTER80\",\"num_speculative_tokens\":7}" --max-num-batched-tokens 4096
[ -n "$DIGER" ] && kos translategemma /models/google/translategemma-27b-it tg
[ -n "$DIGER" ] && kos gemma3-it /models/google/gemma-3-27b-it gemma

unset HF_HOME; export HF_HUB_OFFLINE=1   # COMET onbellegi HOME altinda (/w/hf/.cache/huggingface); hub sorgusu yapma
echo "=== skor $(date)"
/w/kalite/venv/bin/python $K/skor.py || dur "skor.py"
echo "=== KALITE BITTI $(date)"
