#!/bin/bash
# Bilge-gemma3-27b-translate DFlash provasi, uctan uca ve kaldigi yerden devam edebilir.
# Her adim bitince $O/.adim-<ad> olusur; betik yeniden calistirilirsa biten adimlar atlanir.
# kullanim (container icinde): N=600 O=/w/out/bilge1 bash /w/tg/bilge.sh
set -uo pipefail
export M=${M:-/models/BILGEM-AI/Bilge-gemma3-27b-translate}
export O=${O:-/w/out/bilge1}
N=${N:-600}
RUN=${RUN:-bilge27b-dflash-$N}
EPOCH=${EPOCH:-5}
LAYERS="2 31 59"
# drafter tarifi (varsayilan: ilk prova degerleri; guncel speculators tarifi: KATMAN=5 BLOK=16 LR=3e-4)
KATMAN=${KATMAN:-3}
BLOK=${BLOK:-8}
LR=${LR:-1e-3}
ANKOR=${ANKOR:-512}
CKPTS=${CKPTS:-$O/checkpoints}
ONCEKI=${ONCEKI:-}     # devam egitimi: onceki drafter checkpoint'i (--from-pretrained; katman sayisi ondan gelir)
OLC_CKPT=${OLC_CKPT:-} # olcumde son checkpoint yerine bu kullanilir
SADECE=${SADECE:-}   # "veri": ceviriden sonra dur
ETIKET=${ETIKET:-}   # ayni veride ikinci tarif: egitim/olcum isaretleri ve cikti adlari bu ekle ayrilir
SWAP=http://127.0.0.1:9292
SWAP_MODEL=bilge-gemma3-27b-translate-vllm
. /w/tg/ortak.sh
mkdir -p $O
adim() { [ -f $O/.adim-$1 ]; }
bitir() { touch $O/.adim-$1; echo "=== $1 BITTI $(date)"; }
dur() { echo "!!! HATA: $*  ($(date))"; exit 1; }

# 1) llama-swap'i bosalt (yalnizca Bilge yukluyse; baska model varsa dokunma, dur)
calisan=$(curl -s $SWAP/running | /opt/spec/bin/python -c 'import json,sys; print(" ".join(r["model"] for r in json.load(sys.stdin)["running"]))')
if [ -n "$calisan" ]; then
  [ "$calisan" = "$SWAP_MODEL" ] || dur "llama-swap'te baska model calisiyor: $calisan. Bosaltilmasi icin sahibine sorulmali."
  echo "=== llama-swap bosaltiliyor ($calisan) $(date)"
  curl -s $SWAP/unload >/dev/null
  for i in $(seq 60); do [ "$(curl -s $SWAP/running)" = '{"running":[]}' ] && break; sleep 5; done
  sleep 15
fi
free -g | head -2

# 2) Ceviri: kendi vLLM sunucumuz, yuksek es zamanlilik (cihaz yalnizca bu iste). Yarim kalirsa ceviri-ham.jsonl'dan devam.
if ! adim veri; then
  echo "=== ceviri sunucusu $(date)"
  sunucu gen.log vllm serve $M --port 8077 --gpu-memory-utilization ${GEN_UTIL:-0.8} --max-model-len 2048 \
    --max-num-seqs ${ESZ:-64} --limit-mm-per-prompt '{"image":0}' || dur "ceviri sunucusu"
  echo "=== veri $(date)"
  URL=http://localhost:8077 SERVED=$M ESZ=${ESZ:-64} /opt/spec/bin/python /w/tg/veri2.py $M $O $N || { kapat; dur "veri2.py"; }
  kapat
  bitir veri
fi
[ "$SADECE" = veri ] && { echo "=== SADECE=veri, duruluyor $(date)"; exit 0; }

# 3) Hidden state cikarma (ucuz; yarim kaldiysa bastan)
if ! adim cikarma; then
  echo "=== veri hazirlama $(date)"
  rm -rf $O/data
  /opt/spec/bin/speculators prepare-data --model $M --data $O/train.jsonl --output $O/data --seq-length 1024 --no-skip-token-freq || dur "prepare-data"
  echo "=== ara cikti sunucusu $(date)"
  sunucu extract.log python3 /opt/speculators-src/scripts/launch_vllm.py $M --target-layer-ids $LAYERS -- --port 8077 --gpu-memory-utilization 0.7 --max-model-len 2048 --limit-mm-per-prompt '{"image":0}' || dur "cikarma sunucusu"
  /opt/spec/bin/speculators generate-offline-data --preprocessed-data $O/data --endpoint http://localhost:8077/v1 --output $O/data/hidden_states --concurrency 16 || { kapat; dur "generate-offline-data"; }
  kapat
  du -sh $O/data/hidden_states
  /opt/spec/bin/python /w/tg/dogrula.py || echo "DOGRULAMA CALISMADI (devam ediliyor)"
  bitir cikarma
fi
[ "$SADECE" = cikarma ] && { echo "=== SADECE=cikarma, duruluyor $(date)"; exit 0; }

# 4) Egitim (speculators ayni save-path'te son checkpoint'ten kendiliginden devam eder)
if ! adim egitim$ETIKET; then
  echo "=== egitim $(date)"
  ( while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,utilization.gpu --format=csv,noheader) $(nvidia-smi -q -d PERFORMANCE | grep -E 'Active|Slowdown' | grep -v 'Not Active' | tr -s ' ' | tr '\n' ';')"; sleep 60; done >> $O/isi.log 2>&1 ) &
  ISI=$!
  if [ -n "$ONCEKI" ]; then TASLAK=(--from-pretrained $ONCEKI); else TASLAK=(--num-layers $KATMAN); fi
  /opt/spec/bin/speculators train --verifier-name-or-path $M --data-path $O/data --save-path $CKPTS \
    --hidden-states-path $O/data/hidden_states --on-missing skip --speculator-type dflash --block-size $BLOK \
    --max-anchors $ANKOR "${TASLAK[@]}" --lr $LR --target-layer-ids $LAYERS --draft-vocab-size 32000 --total-seq-len 1024 \
    --epochs $EPOCH --logger wandb --run-name $RUN
  KOD=$?
  kill $ISI 2>/dev/null
  [ $KOD = 0 ] || dur "egitim cikis kodu $KOD"
  bitir egitim$ETIKET
fi

# 5) Olcum: taban ve DFlash, uc test setinde
CKPT=${OLC_CKPT:-$(ls -d $CKPTS/[0-9]* | sort -V | tail -1)}
SPEC="{\"method\":\"dflash\",\"model\":\"$CKPT\",\"num_speculative_tokens\":$((BLOK - 1))}"
for tag in taban dflash$ETIKET; do
  adim olc-$tag && continue
  echo "=== olcum $tag $(date)  ($CKPT)"
  EK=(); [ $tag != taban ] && EK=(--speculative-config "$SPEC" --max-num-batched-tokens 4096)  # 2048 sinirinda blok-16 isinmasi RoPE tasmasiyla cokuyor
  sunucu serve-$tag.log vllm serve $M "${EK[@]}" --port 8077 --gpu-memory-utilization 0.7 --max-model-len 2048 --limit-mm-per-prompt '{"image":0}' || dur "olcum sunucusu $tag"
  for t in wiki:test.json eamt:test-eamt.json cok:test-cokturlu.json; do
    TEST=${t#*:} /opt/spec/bin/python /w/tg/olc.py $tag-${t%%:*} || { kapat; dur "olc.py $tag ${t%%:*}"; }
  done
  kapat
  bitir olc-$tag
done
ETIKET=$ETIKET /opt/spec/bin/python -c '
import json, os
O, E = os.environ["O"], os.environ["ETIKET"]
for t in ("wiki", "eamt", "cok"):
    a = json.load(open("%s/cikti-taban-%s.json" % (O, t))); b = json.load(open("%s/cikti-dflash%s-%s.json" % (O, E, t)))
    print("SONUC %-4s birebir ayni cikti: %d/%d" % (t, sum(x == y for x, y in zip(a, b)), len(a)))
'
echo "=== PROVA BITTI $(date)"
