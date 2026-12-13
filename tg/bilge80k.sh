#!/bin/bash
# 80k devam zinciri: yeni 40k veri + cikarma, eski 40k ile birlestirme, 40k drafter'dan devam egitimi (2 epoch),
# her iki epoch checkpoint'inin olcumu. Yeniden calistirilirsa biten adimlar atlanir.
# kullanim (container icinde): bash /w/tg/bilge80k.sh
set -uo pipefail
A=/w/out/bilge40k
B=/w/out/bilge80k-ek
C=/w/out/bilge80k
dur() { echo "!!! HATA: $*  ($(date))"; exit 1; }

echo "##### 1) yeni 40k: ceviri ve cikarma $(date)"
TOHUM=22 HARIC=$A TEST_KAYNAK=$A N=40000 O=$B SADECE=cikarma RUN=x bash /w/tg/bilge.sh || dur "yeni 40k"

echo "##### 2) birlestirme $(date)"
mkdir -p $C
if [ ! -f $C/.adim-cikarma ]; then
  /opt/spec/bin/python /w/tg/birlestir.py $A $B $C || dur "birlestir.py"
  cp $A/test*.json $A/cikti-taban-*.json $C/ || dur "test dosyalari"
  touch $C/.adim-veri $C/.adim-cikarma $C/.adim-olc-taban   # taban olcumu 40k ile ayni test setinde yapildi
fi

echo "##### 3) devam egitimi (2 epoch) ve son epoch olcumu $(date)"
N=80000 O=$C EPOCH=2 LR=3e-4 ONCEKI=$A/checkpoints/2 RUN=bilge27b-dflash-80k bash /w/tg/bilge.sh || dur "egitim/olcum"

echo "##### 4) 1. epoch checkpoint'inin olcumu $(date)"
touch $C/.adim-egitim-e1
N=80000 O=$C ETIKET=-e1 OLC_CKPT=$C/checkpoints/0 bash /w/tg/bilge.sh || dur "epoch 1 olcumu"
echo "##### 80K BITTI $(date)"
