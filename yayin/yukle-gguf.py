from huggingface_hub import HfApi
api = HfApi()
A = "Tuguberk/Tuguberk-Bilge-gemma3-27b-translate-DFlash"
Q = "Tuguberk/Tuguberk-Bilge-gemma3-27b-translate-Q8_0-GGUF"
api.upload_folder(repo_id=A, folder_path="/w/yayin/Tuguberk-Bilge-gemma3-27b-translate-DFlash",
                  allow_patterns=["README.md", "NOTICE", "gguf/*"],
                  commit_message="Adapter olarak isaretlendi; llama.cpp icin drafter GGUF eklendi")
print("adapter reposu tamam", flush=True)
api.create_repo(Q, repo_type="model", private=True, exist_ok=True)
api.upload_folder(repo_id=Q, folder_path="/w/yayin/Tuguberk-Bilge-gemma3-27b-translate-Q8_0-GGUF",
                  commit_message="Bilge-gemma3-27b-translate Q8_0 GGUF, model karti ve lisans belgeleri")
api.update_repo_settings(Q, gated="auto")
for r in (A, Q):
    i = api.model_info(r, files_metadata=True)
    print(r, "private:", i.private, "gated:", i.gated, "relation:", (i.card_data or {}).get("base_model_relation"))
    for s in i.siblings: print("  ", s.rfilename, s.size)
