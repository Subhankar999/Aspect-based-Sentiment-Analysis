import os
from huggingface_hub import hf_hub_download

MODEL_REPO = "subho31/ABSAsentiment"

MODEL_PATH = hf_hub_download(
    repo_id=MODEL_REPO,
    filename="bert_absa_model.pth",
    token=os.getenv("HF_TOKEN") or None
)