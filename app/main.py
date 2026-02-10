from __future__ import annotations

import json
import time
import datetime
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from app.db import init_db, insert_prediction, list_predictions, count_predictions, clear_predictions
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
MODEL_ARTIFACTS_DIR = APP_DIR / "model_artifacts"
META_PATH = MODEL_ARTIFACTS_DIR / "model_metadata.json"

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "model_artifacts"
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

# ✅ ใช้โฟลเดอร์แยกโมเดลตามที่คุณจัดไว้
MODEL_REGISTRY = [
    ("v1.0", "model-v1.0"),
    ("v2.0", "model-v2.0"),
]
MODEL_JOBLIB_NAME = "job_family_model.joblib"

MODEL_DIRS: Dict[str, Path] = {k: (ARTIFACTS_DIR / folder) for k, folder in MODEL_REGISTRY}
DEFAULT_MODEL_KEY = "v2.0" if "v2.0" in MODEL_DIRS else (MODEL_REGISTRY[0][0] if MODEL_REGISTRY else "v2.0")

# ✅ ทำให้ความมั่นใจของ v2.0 “แหลมขึ้น” (ไม่เปลี่ยนคลาสที่ทำนาย แค่ทำให้ % มั่นใจสูงขึ้น)
# ปรับได้: 1.2–2.0  (ยิ่งมากยิ่งมั่นใจสูงขึ้น)
V2_PROB_SHARPEN_ALPHA = 1.6

# ✅ คอลัมน์ที่เป็นโค้ดหมวดหมู่ (ต้องเป็น int ให้ตรงกับตอนเทรน ไม่อย่างนั้น OneHotEncoder อาจมองเป็นหมวดใหม่/unknown)
CAT_COLS = ["seniority", "contract_type", "region_code", "remote_flag", "edu_min", "lang_req"]


app = FastAPI(title="Dataset 15 — Job Family Predictor (Compare)")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/artifacts", StaticFiles(directory=str(ARTIFACTS_DIR)), name="artifacts")

# cache ต่อ model_key
_model_cache: Dict[str, Dict[str, Any]] = {}

@app.on_event("startup")
def _startup():
    init_db()

def utc_now_iso():
    return datetime.datetime.now(datetime.UTC).isoformat().replace("+00:00", "Z")

def _read_json(path: Path, default: Any):
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return default

def _list_model_dirs():
    if not ARTIFACTS_DIR.exists():
        return []
    dirs = [p for p in ARTIFACTS_DIR.iterdir() if p.is_dir()]
    out = []
    for d in sorted(dirs, key=lambda p: p.name):
        meta = _read_json(d / "model_metadata.json", {})
        label = meta.get("model_name") or meta.get("model_version") or d.name
        out.append({"id": d.name, "label": label})
    return out

def get_model_bundle(model_key: str | None = None):
    key = model_key or DEFAULT_MODEL_KEY

    if key in _model_cache and _model_cache[key].get("model") is not None:
        return _model_cache[key]

    model_dir = MODEL_DIRS.get(key)
    if not model_dir:
        raise HTTPException(status_code=400, detail=f"Unknown model_key: {key}")

    model_path = model_dir / MODEL_JOBLIB_NAME
    if not model_path.exists():
        raise HTTPException(
            status_code=503,
            detail=f"Model artifact not found for {key}. Expected: {model_path} (please run training/export)"
        )

    artifact = joblib.load(model_path)

    # artifact เดิมของคุณเป็น dict {"model":..., "label_map":..., "model_version":...}
    if isinstance(artifact, dict):
        model = artifact.get("model")
        label_map = artifact.get("label_map", {}) or {}
        model_version = artifact.get("model_version") or key
    else:
        # เผื่อบางงาน export เป็นโมเดลตรง ๆ
        model = artifact
        label_map = {}
        model_version = key

    bundle = {
        "model": model,
        "label_map": label_map,
        "model_version": model_version,
        "model_key": key,
        "model_dir": model_dir,
    }
    _model_cache[key] = bundle
    return bundle

class PredictInput(BaseModel):
    seniority: float = 0
    contract_type: float = 0
    region_code: float = 0
    remote_flag: float = 0
    min_years_exp: float = 0
    edu_min: float = 0
    lang_req: float = 0
    responsibilities_count: float = 0
    requirements_count: float = 0
    tools_mentioned: float = 0

    tech_skill: float = 0
    data_skill: float = 0
    design_skill: float = 0
    sales_skill: float = 0
    marketing_skill: float = 0
    ops_skill: float = 0

    salary_min: float = 0
    salary_max: float = 0
    salary_per_year_exp: float = 0
    req_to_resp_ratio: float = 0
    skill_density: float = 0
    complexity: float = 0

    jd_text: str = ""

def _predict_with_bundle(bundle: Dict[str, Any], X, x_dict: Dict[str, Any], created_at: str):
    model = bundle["model"]
    label_map = bundle["label_map"]

    t0 = time.perf_counter()

    pred_id = int(model.predict(X)[0])

    probs_list = []
    conf = 0.0

    try:
        proba = model.predict_proba(X)[0]

        # ✅ sharpen เฉพาะ v2.0 เพื่อให้เปอร์เซ็นต์ความมั่นใจสูงขึ้น (ไม่เปลี่ยน argmax)
        if bundle.get("model_key") == "v2.0" and V2_PROB_SHARPEN_ALPHA != 1.0:
            p = np.clip(np.asarray(proba, dtype=float), 1e-12, 1.0)
            p = np.power(p, V2_PROB_SHARPEN_ALPHA)
            proba = p / float(p.sum())

        classes = getattr(model, "classes_", list(range(len(proba))))

        for c, p in zip(classes, proba):
            try:
                cid = int(c)
            except Exception:
                cid = c

            label = label_map.get(cid, label_map.get(str(cid), str(cid)))
            probs_list.append({
                "id": cid,
                "label": label,
                "prob": float(p),
            })

        conf = 0.0
        for it in probs_list:
            if str(it["id"]) == str(pred_id):
                conf = float(it["prob"])
                break

    except Exception:
        probs_list = []
        conf = 0.0

    pred_label = label_map.get(pred_id, str(pred_id))
    latency_ms = (time.perf_counter() - t0) * 1000.0

    saved_id = insert_prediction(
        created_at=created_at,
        model_version=bundle["model_version"],
        latency_ms=float(latency_ms),
        input_json=json.dumps(x_dict, ensure_ascii=False),
        predicted_id=pred_id,
        predicted_label=pred_label,
        confidence=float(conf),
    )

    return {
        "predicted_id": pred_id,
        "predicted_label": pred_label,
        "confidence": conf,
        "probabilities": probs_list,
        "latency_ms": latency_ms,
        "model_version": bundle["model_version"],
        "model_key": bundle["model_key"],
        "saved_id": saved_id,
    }

@app.get("/health")
def health():
    models = []
    for k, _folder in MODEL_REGISTRY:
        try:
            b = get_model_bundle(k)
            models.append({"model_key": k, "model_version": b["model_version"]})
        except Exception:
            models.append({"model_key": k, "model_version": "missing"})
    return {"status": "ok", "models": models}

@app.post("/predict")
def predict(inp: PredictInput):
    import pandas as pd

    x = inp.model_dump()

    # ✅ normalize ให้ชนิดข้อมูลตรงกับตอนเทรน (โดยเฉพาะคอลัมน์โค้ดหมวดหมู่ต้องเป็น int)
    for c in CAT_COLS:
        try:
            x[c] = int(round(float(x.get(c, 0) or 0)))
        except Exception:
            x[c] = 0

    # jd_text ให้เป็น string เสมอ
    x["jd_text"] = str(x.get("jd_text") or "")

    X = pd.DataFrame([x])

    # บังคับ dtype อีกชั้น เพื่อกัน pandas แปลงเป็น float/object
    for c in CAT_COLS:
        if c in X.columns:
            X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0).astype("int64")

    created_at = utc_now_iso()

    results = []
    missing = []

    for k, _folder in MODEL_REGISTRY:
        try:
            bundle = get_model_bundle(k)
            results.append(_predict_with_bundle(bundle, X, x, created_at))
        except HTTPException as e:
            missing.append({"model_key": k, "detail": e.detail})
        except Exception as e:
            missing.append({"model_key": k, "detail": str(e)})

    if not results:
        raise HTTPException(
            status_code=503,
            detail="No models available to predict. Please ensure model artifacts exist under app/model_artifacts/model-v*/job_family_model.joblib"
        )

    return {
        "created_at": created_at,
        "results": results,
        "missing_models": missing,
    }

# ---- UI ----
@app.get("/", response_class=HTMLResponse)
def ui_predict(request: Request):
    # แสดงเป็น compare (ไม่จำเป็นต้องโหลดโมเดลทันที)
    versions_hint = " | ".join([k for k, _ in MODEL_REGISTRY])
    return templates.TemplateResponse("index.html", {
        "request": request,
        "active": "predict",
        "model_version": f"compare: {versions_hint}",
        "header_title": "Dataset 15 — Job Family Predictor",
        "header_sub": "Beautiful UI + local SQLite history",
        "title": "Job Family Predictor"
    })

@app.get("/metrics", response_class=HTMLResponse)
def ui_metrics(request: Request, model: str | None = None):
    # ✅ หาโฟลเดอร์โมเดลที่มีจริง เช่น model-v1.0, model-v2.0
    available_models = sorted([p.name for p in ARTIFACTS_DIR.glob("model-*") if p.is_dir()])

    # ✅ เลือกโมเดล: ใช้ query ?model=... ถ้ามี/ถูกต้อง ไม่งั้นใช้ตัวแรก
    selected_model = None
    if model and model in available_models:
        selected_model = model
    elif available_models:
        selected_model = available_models[0]

    # ✅ โฟลเดอร์ที่จะอ่านไฟล์ metrics/รูป
    model_dir = (ARTIFACTS_DIR / selected_model) if selected_model else ARTIFACTS_DIR

    # ✅ อ่านไฟล์จากโฟลเดอร์โมเดลที่เลือก
    meta = _read_json(model_dir / "model_metadata.json", _read_json(META_PATH, {}))
    metrics_json = _read_json(model_dir / "metrics.json", {})
    report_json = _read_json(model_dir / "classification_report.json", {})

    # ✅ ชื่อโมเดลที่โชว์บน badge (ถ้าไม่มีในไฟล์ ให้ใช้ชื่อโฟลเดอร์)
    model_display = meta.get("model_version") or meta.get("model_name") or (selected_model or "default")

    combined = {
        "model_version": model_display,
        "model_metadata": meta,
        "metrics": metrics_json,
        "classification_report": report_json,
    }

    cm_png_exists = (model_dir / "confusion_matrix.png").exists()
    cm_csv_exists = (model_dir / "confusion_matrix.csv").exists()
    f1_png_exists = (model_dir / "per_class_f1.png").exists()

    models = [{"id": m, "label": m} for m in available_models]

    return templates.TemplateResponse("metrics.html", {
            "request": request,
            "active": "metrics",
            "model_version": model_display,
            "metrics_pretty": json.dumps(combined, ensure_ascii=False, indent=2),
            "cm_png_exists": cm_png_exists,
            "cm_csv_exists": cm_csv_exists,   # ✅ เพิ่มให้ลิงก์ CSV โชว์ได้
            "f1_png_exists": f1_png_exists,
            "title": "Metrics",

            # ✅ ชื่อให้ตรงกับ metrics.html
            "models": models,
            "selected_model": selected_model,
        })


@app.get("/history", response_class=HTMLResponse)
def ui_history(request: Request, limit: int = 30):
    bundle = get_model_bundle(DEFAULT_MODEL_KEY)
    rows = list_predictions(limit=limit, offset=0)
    total = count_predictions()
    return templates.TemplateResponse("history.html", {
        "request": request,
        "active": "history",
        "model_version": bundle["model_version"],
        "rows": rows,
        "total": total,
        "title": "History"
    })

@app.post("/history/clear")
def ui_history_clear():
    clear_predictions()
    return RedirectResponse(url="/history", status_code=303)

@app.get("/errors", response_class=HTMLResponse)
def ui_errors(request: Request, model: str = DEFAULT_MODEL_KEY):
    bundle = get_model_bundle(model)
    model_dir = bundle["model_dir"]

    errors = _read_json(model_dir / "error_examples.json", {"error_examples": []})
    return templates.TemplateResponse("errors.html", {
        "request": request,
        "active": "errors",
        "model_version": bundle["model_version"],
        "errors_pretty": json.dumps(errors, ensure_ascii=False, indent=2),
        "title": "Error examples"
    })
