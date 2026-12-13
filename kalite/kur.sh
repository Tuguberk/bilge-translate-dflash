#!/bin/bash
# Kalite testi ortami: ayri venv (torch/transformers imajdakiler kalir), test setleri, COMET-22.
set -e
K=/w/kalite; mkdir -p $K/veri $K/hf
cd $K
if [ ! -x venv/bin/python ]; then /opt/spec/bin/python -m venv --system-site-packages venv; fi
/opt/spec/bin/python -m pip freeze 2>/dev/null | grep -iE "^(torch|transformers|numpy|tokenizers|huggingface.hub|safetensors)==" > kisit.txt
cat kisit.txt
timeout 600 venv/bin/pip install -q --only-binary :all: -c kisit.txt sacrebleu pytorch-lightning torchmetrics jsonargparse entmax scipy pandas 2>&1 | grep -v notice | tail -3; venv/bin/pip install -q --no-deps unbabel-comet 2>&1 | grep -v notice | tail -3
venv/bin/python -c "import sacrebleu, comet, torch, transformers; print('PAKETLER OK', sacrebleu.__version__, torch.__version__, transformers.__version__)"
export HF_TOKEN=$(cat /tok) HF_HOME=$K/hf
venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download, hf_hub_download, list_repo_files
import json
p = snapshot_download("Unbabel/wmt22-comet-da")
print("COMET", p)
fl = [f for f in list_repo_files("openlanguagedata/flores_plus", repo_type="dataset") if "devtest" in f and ("eng_Latn" in f or "tur_Latn" in f)]
print("FLORES dosyalari", fl)
for f in fl: hf_hub_download("openlanguagedata/flores_plus", f, repo_type="dataset", local_dir="/w/kalite/veri/flores")
hf_hub_download("wmt/wmt18", "tr-en/test-00000-of-00001.parquet", repo_type="dataset", local_dir="/w/kalite/veri/wmt18")
from datasets import load_dataset
ds = load_dataset("BILGEM-AI/EA-MT-Benchmark-1375", split="train", revision="3c7210df21eb47b99faa0a7aa5d686d363543a99")
print("EA-MT", len(ds), ds.column_names); print(json.dumps(ds[0], ensure_ascii=False)[:700])
PY
