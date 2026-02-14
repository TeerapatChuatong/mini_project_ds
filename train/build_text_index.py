"""Build text index for job families using sentence-transformers.

Saves: app/model_artifacts/text_index.npz

Usage:
    python train/build_text_index.py --model intfloat/multilingual-e5-base
"""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "15.job_description_synthetic.csv"
OUT_DIR = ROOT / "app" / "model_artifacts"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "text_index.npz"


def build(model_name: str = "intfloat/multilingual-e5-base"):
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as e:
        raise RuntimeError("Please install sentence-transformers and torch before running this script") from e

    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    # group by job_family and concatenate jd_texts
    grouped = df.groupby('job_family')['jd_text'].apply(lambda s: ' \n '.join(s.dropna().astype(str).tolist())).to_dict()

    ids = []
    texts = []
    for k, txt in grouped.items():
        ids.append(int(k))
        texts.append(str(txt))

    print(f"Building embeddings for {len(ids)} job families using {model_name}...")
    model = SentenceTransformer(model_name)
    emb = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    emb = emb.astype('float32')

    # save
    np.savez_compressed(OUT_PATH, ids=np.array(ids), texts=np.array(texts, dtype=object), embeddings=emb)
    print(f"Saved text index to {OUT_PATH}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='intfloat/multilingual-e5-base')
    args = p.parse_args()
    build(args.model)
