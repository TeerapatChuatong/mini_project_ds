from __future__ import annotations
from sklearn.base import BaseEstimator, TransformerMixin
from pathlib import Path
import numpy as np
import json
import time
import os

def clean_text(s: str) -> str:
    return " ".join(str(s).lower().split())


class TextSelector(BaseEstimator, TransformerMixin):
    def __init__(self, col: str):
        self.col = col

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[self.col].fillna("").astype(str).values


# ADDED: Text index loader and ensemble logic
APP_DIR = Path(__file__).resolve().parent
TEXT_INDEX_PATH = APP_DIR / "model_artifacts" / "text_index.npz"

_TEXT_INDEX = None
_EMBED_MODEL = None
DEBUG = os.environ.get("APP_DEBUG", "0") in ("1", "true", "True")

def _load_text_index():
    global _TEXT_INDEX
    if _TEXT_INDEX is not None:
        return _TEXT_INDEX
    if not TEXT_INDEX_PATH.exists():
        _TEXT_INDEX = None
        return None
    try:
        data = np.load(TEXT_INDEX_PATH, allow_pickle=True)
        ids = data["ids"].tolist()
        texts = data["texts"].tolist()
        emb = data["embeddings"]
        # normalize embeddings
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        embn = emb / norms
        _TEXT_INDEX = {"ids": ids, "texts": texts, "embeddings": embn}
        return _TEXT_INDEX
    except Exception:
        _TEXT_INDEX = None
        return None


def _load_embed_model(model_name: str = "intfloat/multilingual-e5-base"):
    global _EMBED_MODEL
    if _EMBED_MODEL is not None:
        return _EMBED_MODEL
    try:
        from sentence_transformers import SentenceTransformer
        _EMBED_MODEL = SentenceTransformer(model_name)
        return _EMBED_MODEL
    except Exception:
        _EMBED_MODEL = None
        return None


def _embed_texts(texts):
    mdl = _load_embed_model()
    if mdl is None:
        return None
    emb = mdl.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return emb


def _softmax(x):
    ex = np.exp(x - np.max(x))
    return ex / ex.sum()


def _get_p_text(job_detail_text: str, classes: list):
    """Compute p_text vector aligned to class ids (classes can be numeric ids).
    Returns numpy array with probabilities aligned to classes order, or None if cannot compute."""
    if not job_detail_text or len(job_detail_text.strip()) < 20:
        return None
    idx = _load_text_index()
    if not idx:
        return None
    mdl = _load_embed_model()
    if mdl is None:
        return None

    # compute embedding and normalize
    emb_q = mdl.encode([job_detail_text], convert_to_numpy=True, show_progress_bar=False)
    if emb_q is None or emb_q.shape[0] == 0:
        return None
    v = emb_q[0].astype(np.float32)
    nv = np.linalg.norm(v)
    if nv == 0:
        return None
    v = v / nv

    # cosine similarities to indexed class embeddings
    embs = idx["embeddings"]  # shape (num_classes, dim)
    sims = embs.dot(v)

    # Aggregate sims per class id (index stores one vector per job-family id)
    # idx["ids"] aligned with sims
    # Map classes list to positions
    id_list = idx["ids"]
    # produce score per class in same order as classes
    scores = np.zeros(len(classes), dtype=float)
    for pos, fam_id in enumerate(id_list):
        # find position of fam_id in classes
        try:
            ci = list(classes).index(int(fam_id))
        except Exception:
            try:
                ci = list(classes).index(fam_id)
            except Exception:
                ci = None
        if ci is not None:
            scores[ci] = max(scores[ci], float(sims[pos]))

    # if all zeros, fallback
    if np.all(scores == 0):
        return None

    # convert to softmax
    return _softmax(scores)


def ensemble_predict(*, bundle: dict, X, job_detail_text: str = "", selected_track: str = "", alpha: float = 0.65):
    """Return ensemble prediction merging questionnaire model probs + p_text.
    bundle: returned from get_model_bundle (contains model, label_map, model_key)
    returns: dict with predicted_id, probabilities(list), confidence, latency_ms
    """
    t0 = time.perf_counter()
    model = bundle.get("model")
    label_map = bundle.get("label_map", {})

    # get p_questionnaire
    probs = None
    classes = None
    try:
        proba = model.predict_proba(X)[0]
        classes = getattr(model, "classes_", list(range(len(proba))))
        # align to numpy
        probs = np.asarray(proba, dtype=float)
    except Exception:
        # fallback: use predict and one-hot
        try:
            pred = model.predict(X)[0]
            classes = getattr(model, "classes_", [pred])
            probs = np.zeros(len(classes), dtype=float)
            for i, c in enumerate(classes):
                if str(c) == str(pred):
                    probs[i] = 1.0
        except Exception:
            classes = []
            probs = np.array([])

    if probs is None or len(probs) == 0:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {"predicted_id": None, "probabilities": [], "confidence": 0.0, "latency_ms": latency_ms}

    # compute p_text if possible
    p_text = _get_p_text(job_detail_text, classes)

    if p_text is None:
        p_final = probs / float(probs.sum())
    else:
        # combine
        p_q = probs / float(probs.sum())
        p_final = alpha * p_q + (1.0 - alpha) * p_text
        p_final = p_final / float(p_final.sum())

    # If selected_track is provided, apply Track Gating (HARD constraint)
    # Determine allowed class indices by inspecting label_map (safe mapping)
    sel = (selected_track or "").strip().lower()
    if sel:
        allowed_idxs = []
        # label_map may be id->label
        lm = label_map or {}
        # prepare keywords per track
        TRACK_KEYWORDS = {
            "software": ["software", "developer", "engineer", "backend", "frontend", "api", "ซอฟต์แวร์"],
            "data": ["data", "analyst", "scientist", "machine", "sql", "etl", "ข้อมูล"],
            "design": ["design", "ux", "ui", "product designer", "ดีไซน์"],
            "sales": ["sales", "account", "business development", "bd", "ฝ่ายขาย"],
            "marketing": ["marketing", "seo", "campaign", "content", "การตลาด"],
            "ops": ["ops", "operations", "devops", "logistics", "ปฏิบัติการ"]
        }
        keys = TRACK_KEYWORDS.get(sel, [sel])
        # create list of labels for classes
        labels_for_classes = []
        for c in classes:
            lab = lm.get(int(c), lm.get(str(c), None)) if lm else None
            if lab is None:
                lab = str(c)
            labels_for_classes.append(str(lab).lower())

        for i, lab in enumerate(labels_for_classes):
            for kw in keys:
                if kw.lower() in lab:
                    allowed_idxs.append(i)
                    break

        # If none matched heuristically, try matching by index-name mapping (fallback)
        if len(allowed_idxs) == 0:
            fallback_map = {"software": [0], "data": [1], "design": [2], "sales": [3], "marketing": [4], "ops": [5]}
            allowed_idxs = fallback_map.get(sel, [])

        # Debug prints of top3 before/after
        try:
            order_idx = np.argsort(-p_final)
            top_before = [(int(classes[i]) if isinstance(classes[i], (int, np.integer)) else classes[i], float(p_final[i])) for i in order_idx[:3]]
        except Exception:
            top_before = []

        # Apply gating: zero out other classes
        mask = np.zeros_like(p_final)
        for i in allowed_idxs:
            if 0 <= i < len(mask):
                mask[i] = p_final[i]

        if mask.sum() > 0:
            p_final = mask / float(mask.sum())

        try:
            order_idx2 = np.argsort(-p_final)
            top_after = [(int(classes[i]) if isinstance(classes[i], (int, np.integer)) else classes[i], float(p_final[i])) for i in order_idx2[:3]]
        except Exception:
            top_after = []

        if DEBUG:
            print("[ML DEBUG] selected_track=", sel, "allowed_idxs=", allowed_idxs)
            print("[ML DEBUG] top3 before gating:", top_before)
            print("[ML DEBUG] top3 after gating:", top_after)

    # build probabilities list
    probs_list = []
    for c, p in zip(classes, p_final):
        try:
            cid = int(c)
        except Exception:
            cid = c
        label = label_map.get(cid, label_map.get(str(cid), str(cid)))
        probs_list.append({"id": cid, "label": label, "prob": float(p)})

    # pick argmax
    best_idx = int(np.argmax(p_final))
    best_id = int(classes[best_idx])
    confidence = float(p_final[best_idx])

    latency_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "predicted_id": best_id,
        "probabilities": probs_list,
        "confidence": confidence,
        "confidence_percent": float(confidence * 100.0),
        "latency_ms": latency_ms,
    }
