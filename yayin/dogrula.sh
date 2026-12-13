set -u
export HF_HOME=/w/hf/hf-yayin-test
vllm serve /models/BILGEM-AI/Bilge-gemma3-27b-translate --port 8077 --gpu-memory-utilization 0.7 --max-model-len 2048 --limit-mm-per-prompt "{\"image\":0}" --max-num-batched-tokens 4096 --speculative-config "{\"method\":\"dflash\",\"model\":\"Tuguberk/Tuguberk-Bilge-gemma3-27b-translate-DFlash\",\"num_speculative_tokens\":7}" > /w/yayin/dogrula-serve.log 2>&1 &
V=$!
for i in $(seq 450); do curl -sf localhost:8077/health >/dev/null && break; kill -0 $V 2>/dev/null || { echo SUNUCU HATASI; grep -E "Error" /w/yayin/dogrula-serve.log | tail -5; exit 1; }; sleep 2; done
/opt/spec/bin/python - <<"P"
import json, time, urllib.request
B="http://localhost:8077"
m=json.load(urllib.request.urlopen(B+"/v1/models"))["data"][0]["id"]
body={"model":m,"temperature":0,"max_tokens":200,"messages":[{"role":"system","content":"You are a helpful assistant."},{"role":"user","content":"Translate the following segment into Turkish, without additional explanation.\n\nThe Umayyad Mosque in Damascus is one of the largest and oldest mosques in the world, and its architecture influenced many later buildings."}]}
t=time.time(); r=json.load(urllib.request.urlopen(urllib.request.Request(B+"/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"})))
dt=time.time()-t; n=r["usage"]["completion_tokens"]
print("CEVIRI:", r["choices"][0]["message"]["content"]); print("%d token, %.1f tok/s" % (n, n/dt))
P
grep -aoE "Mean acceptance length: [0-9.]+" /w/yayin/dogrula-serve.log | tail -1
grep -ai "Tuguberk" /w/yayin/dogrula-serve.log | head -2 | cut -c1-200
kill $V; wait $V 2>/dev/null; rm -rf /w/hf/hf-yayin-test
