import os
import shutil

from huggingface_hub import snapshot_download

from .config import (
    CLASSICAL_DEFAULT_PATH,
    BERT_DEFAULT_PATH,
)

HF_REPO_ID = "Eyadzz/Viveka"  # ← غيّرها باسمك الحقيقي


def _is_already_downloaded() -> bool:
    required = [
        os.path.join(CLASSICAL_DEFAULT_PATH, "processor.pkl"),
        os.path.join(CLASSICAL_DEFAULT_PATH, "bow_vectorizer.pkl"),
        os.path.join(CLASSICAL_DEFAULT_PATH, "tfidf_vectorizer.pkl"),
        os.path.join(CLASSICAL_DEFAULT_PATH, "svm_models", "svm_bow.pkl"),
        os.path.join(BERT_DEFAULT_PATH, "config.json"),
    ]
    return all(os.path.exists(p) for p in required)


def download_models_if_needed() -> None:
    if _is_already_downloaded():
        print(">> Models already present, skipping download.")
        return

    print(">> Downloading models from Hugging Face Hub...")

    downloaded_root = snapshot_download(
        repo_id=HF_REPO_ID,
        repo_type="model",
    )

    os.makedirs(CLASSICAL_DEFAULT_PATH, exist_ok=True)
    os.makedirs(BERT_DEFAULT_PATH, exist_ok=True)

    #  (processor, vectorizers, embeddings)  repo
    for fname in os.listdir(downloaded_root):
        src = os.path.join(downloaded_root, fname)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(CLASSICAL_DEFAULT_PATH, fname))

    #  svm_models
    svm_src_dir = os.path.join(downloaded_root, "svm_models")
    svm_dst_dir = os.path.join(CLASSICAL_DEFAULT_PATH, "svm_models")
    os.makedirs(svm_dst_dir, exist_ok=True)
    if os.path.exists(svm_src_dir):
        for fname in os.listdir(svm_src_dir):
            src = os.path.join(svm_src_dir, fname)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(svm_dst_dir, fname))

    #  arabert_model
    bert_src_dir = os.path.join(downloaded_root, "arabert_model")
    if os.path.exists(bert_src_dir):
        for fname in os.listdir(bert_src_dir):
            src = os.path.join(bert_src_dir, fname)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(BERT_DEFAULT_PATH, fname))

    print(">> Done. Models placed in:", CLASSICAL_DEFAULT_PATH, "and", BERT_DEFAULT_PATH)