"""speculators formatindaki DFlash drafter'i llama.cpp donusturucusu icin hazirlar.
kullanim: drafter_hf.py DRAFTER_DIZINI CIKTI_DIZINI

- architectures -> DSparkSpeculator: convert_hf_to_gguf.py'de speculators semasini (ic ice
  transformer_layer_config, aux_hidden_state_layer_ids, d2t) okuyan sinif bu adla secilir.
- is_causal -> true: drafter'in kayan pencereli katmanlari egitimde ve vLLM'de nedensel maskeyle
  calisir; donusturucu bu bilgiyi kendiliginden yazmaz. Bu olmadan llama.cpp'de kabul orani ~yariya duser.
- auto_map kaldirilir; agirliklar sembolik baglantiyla kullanilir (kopya yok).
sonra: python convert_hf_to_gguf.py CIKTI_DIZINI --target-model-dir HEDEF_MODEL --outtype bf16 --outfile drafter.gguf
"""
import json
import os
import sys

src, dst = (os.path.abspath(p) for p in sys.argv[1:3])
os.makedirs(dst, exist_ok=True)
c = json.load(open(os.path.join(src, "config.json")))
c["architectures"] = ["DSparkSpeculator"]
c.pop("auto_map", None)
c["is_causal"] = True
json.dump(c, open(os.path.join(dst, "config.json"), "w"), indent=2)
for f in os.listdir(src):
    if f.endswith(".safetensors") and not os.path.exists(os.path.join(dst, f)):
        os.symlink(os.path.join(src, f), os.path.join(dst, f))
print("hazir:", dst)
