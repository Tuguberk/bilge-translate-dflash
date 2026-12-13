#!/bin/bash
# llama.cpp GGUF zinciri (host uzerinde calisir; Python adimlari gx10-speculators konteynerinde):
#  1) Q8_0 hedef tek basina: hiz (tek istek + 16 es zamanli) ve kalite (5387 cumle)
#  2) Q8_0 hedef + DFlash drafter (BF16 GGUF): ayni olcumler
#  3) skor.py
# Isaretler $G/.adim-*; yeniden calistirilirsa biten adimlar atlanir.
set -uo pipefail
P=/srv/gx10-data/dflash-prova
G=$P/gguf
BIN=$P/llama.cpp/build/bin/llama-server
HEDEF=$G/Bilge-gemma3-27b-translate-Q8_0.gguf
DRAFT=$G/Tuguberk-Bilge-27b-translate-DFlash-BF16.gguf
PORT=8078
adim() { [ -f $G/.adim-$1 ]; }
bitir() { touch $G/.adim-$1; echo "=== $1 BITTI $(date)"; }
py() { sudo docker run --rm --user 1001:1001 --network host -e HOME=/w/hf -e B=http://127.0.0.1:$PORT "$@"; }

sunucu() { # etiket, ek argumanlar
  local e=$1; shift
  nohup $BIN -m $HEDEF "$@" -ngl 999 -fa on -np 16 -c 32768 --metrics --jinja --host 127.0.0.1 --port $PORT > $G/srv-$e.log 2>&1 &
  V=$!
  for i in $(seq 200); do curl -sf 127.0.0.1:$PORT/health >/dev/null && return 0; kill -0 $V 2>/dev/null || { echo "!!! sunucu $e oldu"; tail -5 $G/srv-$e.log; return 1; }; sleep 3; done
  return 1
}
kapat() { kill $V; wait $V 2>/dev/null; sleep 10; }

for e in q8-taban q8-dflash; do
  adim $e && continue
  echo "=== $e $(date)"
  EK=(); [ $e = q8-dflash ] && EK=(-md $DRAFT -ngld 999 --spec-type draft-dflash --spec-draft-n-max 7)
  sunucu $e "${EK[@]}" || exit 1
  py -e ESZ=1 -v $P:$P --entrypoint /opt/spec/bin/python gx10-speculators:wandb $G/olc_llama.py $e 2>&1 | grep SONUC | tee -a $G/hiz-sonuc.txt
  py -e ES=16 -v $P:/w -v $P:$P -v /srv/models:/models:ro --entrypoint /w/kalite/venv/bin/python gx10-speculators:wandb \
     /w/kalite/uret.py bilge-llamacpp-$e /models/BILGEM-AI/Bilge-gemma3-27b-translate bilge 2>&1 | grep -E "URET|SONUC|Error|/5387" | tail -4
  grep -a "draft acceptance" $G/srv-$e.log | grep -oE "\( *[0-9]+ accepted / *[0-9]+ generated" | tr -d "(" | awk '{a+=$1; g+=$4} END {if (g) printf "SONUC kalite uretiminde toplam kabul %.1f%% (%d/%d)\n", 100*a/g, a, g}' | tee -a $G/hiz-sonuc.txt
  kapat
  bitir $e
done

echo "=== skor $(date)"
sudo docker run --rm --user 1001:1001 --gpus all --ipc host -e HOME=/w/hf -e HF_HUB_OFFLINE=1 -v $P:/w --entrypoint /w/kalite/venv/bin/python gx10-speculators:wandb \
  /w/kalite/skor.py 2>&1 | grep -E "^(kosu|bilge-taban |bilge-llamacpp|AYNILIK.*llamacpp)"
echo "##### GGUF ZINCIRI BITTI $(date)"
