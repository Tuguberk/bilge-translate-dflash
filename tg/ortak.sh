export HF_HOME=/w/hf
M=${M:-/models/google/translategemma-27b-it}
O=${O:-/w/out/tg1}
mkdir -p $O
sunucu() { # $1=log, gerisi komut
  local log=$1; shift
  "$@" > $O/$log 2>&1 &
  V=$!
  for i in $(seq 900); do curl -sf localhost:8077/health >/dev/null && return 0; kill -0 $V 2>/dev/null || { echo "SUNUCU HATASI ($log)"; grep -E "Error|error" $O/$log | tail -8; return 1; }; sleep 2; done; return 1
}
kapat() { kill $V; wait $V || true; sleep 10; }
