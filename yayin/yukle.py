from huggingface_hub import HfApi
api = HfApi()
REPO = "Tuguberk/Tuguberk-Bilge-gemma3-27b-translate-DFlash"
api.create_repo(REPO, repo_type="model", private=True, exist_ok=True)
api.upload_folder(repo_id=REPO, folder_path="/w/yayin/Tuguberk-Bilge-gemma3-27b-translate-DFlash",
                  commit_message="DFlash drafter (80k, epoch 1), model karti, lisans belgeleri ve olcumler")
try:
    api.update_repo_settings(REPO, gated="auto")
    print("gated: auto")
except Exception as e:
    print("gating ayarlanamadi:", type(e).__name__, str(e)[:200])
info = api.model_info(REPO, files_metadata=True)
print("private:", info.private, "gated:", info.gated)
for s in info.siblings:
    print(s.rfilename, s.size)
