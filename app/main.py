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

from app.db import init_db, insert_run, insert_answers, list_predictions, count_predictions, clear_predictions, get_run_detail, delete_prediction
from app import ml_components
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

# ADDED: mapping from internal question_key -> Thai label used in UI (History detail should match Predict page)
QUESTION_KEY_TO_TH = {
    "seniority": "ระดับตำแหน่ง",
    "contract_type": "ประเภทสัญญาจ้าง",
    "region_code": "รหัสภูมิภาค/โซนพื้นที่",
    "remote_flag": "ทำงานระยะไกล",
    "min_years_exp": "ประสบการณ์ขั้นต่ำ (ปี)",
    "edu_min": "วุฒิขั้นต่ำ",
    "lang_req": "ข้อกำหนดด้านภาษา",
    "responsibilities_count": "จำนวนหัวข้อ/บูลเล็ต ‘หน้าที่ความรับผิดชอบ’",
    "requirements_count": "จำนวนหัวข้อ/บูลเล็ต ‘คุณสมบัติ/ข้อกำหนด’",
    "tools_mentioned": "จำนวนเครื่องมือ/เทคที่กล่าวถึง",
    "tech_skill": "ทักษะสายซอฟต์แวร์",
    "data_skill": "ทักษะสายข้อมูล",
    "design_skill": "ทักษะสายดีไซน์",
    "sales_skill": "ทักษะฝ่ายขาย",
    "marketing_skill": "ทักษะการตลาด",
    "ops_skill": "ทักษะสายปฏิบัติการ/ออปส์",
    "salary_min": "เงินเดือนขั้นต่ำ",
    "salary_max": "เงินเดือนสูงสุด",
    "salary_per_year_exp": "เงินเดือนเฉลี่ยต่อปีต่อประสบการณ์",
    "req_to_resp_ratio": "อัตราส่วน requirement ต่อ responsibility",
    "skill_density": "ความหนาแน่นทักษะ",
    "complexity": "ความซับซ้อนของงาน",
    "selected_track": "เลือกสายงาน",
}


app = FastAPI(title="Dataset 15 — Job Family Predictor (Compare)")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/artifacts", StaticFiles(directory=str(ARTIFACTS_DIR)), name="artifacts")

# cache ต่อ model_key
_model_cache: Dict[str, Dict[str, Any]] = {}

@app.on_event("startup")
def _startup():
    init_db()

# CHANGED: Debug flag to enable extra logging for payloads/boost behavior
import os
DEBUG = os.environ.get("APP_DEBUG", "0") in ("1", "true", "True")

# Control whether top-k probabilities are included in UI responses (and rendering)
# Default: off in production; enable with env INCLUDE_TOPK=1 for debugging
INCLUDE_TOPK = os.environ.get("INCLUDE_TOPK", "0") in ("1", "true", "True")

# Centralized label maps for categorical fields (int codes -> {th, en})
CATEGORY_LABELS: Dict[str, Dict[int, Dict[str, str]]] = {
    "seniority": {
        0: {"th": "ฝึกงาน", "en": "Intern"},
        1: {"th": "จูเนียร์", "en": "Junior"},
        2: {"th": "ระดับกลาง", "en": "Mid"},
        3: {"th": "ซีเนียร์", "en": "Senior"},
        4: {"th": "หัวหน้า/ลีด", "en": "Lead"},
    },
    "contract_type": {
        0: {"th": "เต็มเวลา", "en": "Full-time"},
        1: {"th": "สัญญาจ้าง", "en": "Contract"},
        2: {"th": "ฝึกงาน", "en": "Internship"},
    },
    "remote_flag": {
        0: {"th": "ไม่ได้/น้อย", "en": "No"},
        1: {"th": "ได้", "en": "Yes"},
    },
    "edu_min": {
        0: {"th": "ไม่กำหนด/อะไรก็ได้", "en": "Any"},
        1: {"th": "ปริญญาตรี", "en": "Bachelor"},
        2: {"th": "ปริญญาโท", "en": "Master"},
        3: {"th": "ปริญญาเอก", "en": "PhD"},
    },
    "lang_req": {
        0: {"th": "ภาษาท้องถิ่นเป็นหลัก", "en": "Local"},
        1: {"th": "ภาษาอังกฤษ", "en": "English"},
        2: {"th": "สองภาษา", "en": "Bilingual"},
    },
}

def _fmt_th_number(v):
    try:
        n = float(v)
    except Exception:
        return str(v)
    # if integer-like, format without decimals
    if abs(n - round(n)) < 1e-9:
        return f"{int(round(n)):,}"
    # otherwise keep reasonable decimals
    return f"{n:,.2f}"

def format_answer(question_key: str, value: str | int | float, lang: str = "th") -> str:
    """Return a human-friendly representation for an answer value according to question_key and lang.

    - categorical fields: map code -> label (th/en) when mapping exists
    - numeric fields: keep numeric but format for TH (commas, units)
    - fallback: return original string
    """
    if value is None:
        return ""

    lang = (lang or "th").lower()
    # try parse numeric
    raw = value
    # categorical mapping
    try:
        # stored answers in DB are strings; attempt int conversion for categorical maps
        if question_key in CATEGORY_LABELS:
            try:
                ival = int(round(float(value)))
                label_dict = CATEGORY_LABELS.get(question_key, {}).get(ival)
                if label_dict:
                    return label_dict.get(lang if lang.startswith('en') else 'th')
            except Exception:
                pass

        # numeric formatting
        if question_key in ("salary_min", "salary_max", "salary_per_year_exp"):
            # numeric currency
            try:
                n = float(value)
            except Exception:
                return str(value)
            if lang.startswith("en"):
                # show with comma separators and simple THB hint
                return f"{int(round(n)):,} THB"
            else:
                return f"{_fmt_th_number(n)} บาท"

        if question_key in ("min_years_exp",):
            try:
                n = int(round(float(value)))
            except Exception:
                return str(value)
            if lang.startswith("en"):
                return f"{n} year{'' if n==1 else 's'}"
            else:
                return f"{n} ปี"

        # default: return original
        return str(raw)
    except Exception:
        return str(value)

# Register Jinja filter for templates (also allow backend to call format_answer)
templates.env.filters["format_answer"] = lambda val, qk, lang='th': format_answer(qk, val, lang)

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
    # ADDED: accept job_detail_text and selected_track from frontend
    job_detail_text: str = ""
    selected_track: str = ""

def _predict_with_bundle(bundle: Dict[str, Any], X, x_dict: Dict[str, Any], created_at: str, selected_track: str = ""):
    # CHANGED: use ml_components.ensemble_predict to get ensemble probabilities (questionnaire + text)
    model = bundle["model"]
    label_map = bundle.get("label_map", {})

    jd_text = str(x_dict.get("job_detail_text") or x_dict.get("jd_text") or "")

    res = ml_components.ensemble_predict(bundle=bundle, X=X, job_detail_text=jd_text, selected_track=selected_track)

    # res expected: {predicted_id, probabilities: [{id,label,prob}], confidence, latency_ms}
    probs_list = res.get("probabilities", [])
    pred_id = res.get("predicted_id")
    conf = float(res.get("confidence") or 0.0)
    # ADDED: provide confidence_percent (0..100) for storage (ml_components may also include this)
    conf_pct = None
    try:
        if res.get("confidence_percent") is not None:
            conf_pct = float(res.get("confidence_percent"))
        else:
            conf_pct = float(conf * 100.0)
    except Exception:
        conf_pct = float(conf * 100.0)
    pred_label = label_map.get(pred_id, label_map.get(str(pred_id), str(pred_id)))

    # Do NOT store here—storage handled at route level (to save run + answers together)
    return {
        "predicted_id": int(pred_id) if pred_id is not None else None,
        "predicted_label": pred_label,
        "confidence": conf,
        "confidence_percent": conf_pct,  # ADDED
        "probabilities": probs_list,
        "latency_ms": float(res.get("latency_ms") or 0.0),
        "model_version": bundle["model_version"],
        "model_key": bundle["model_key"],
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

    # DEBUG: log incoming payload keys of interest
    try:
        if DEBUG:
            print("[APP DEBUG] received predict payload: selected_track=", getattr(inp, 'selected_track', None),
                  "job_detail_text_len=", len(str(getattr(inp, 'job_detail_text', '') or "")),
                  "answers_count~fields=", len(x.keys()))
    except Exception:
        pass

    # ✅ normalize ให้ชนิดข้อมูลตรงกับตอนเทรน (โดยเฉพาะคอลัมน์โค้ดหมวดหมู่ต้องเป็น int)
    for c in CAT_COLS:
        try:
            x[c] = int(round(float(x.get(c, 0) or 0)))
        except Exception:
            x[c] = 0

    # ensure job_detail_text exists (accept both jd_text and job_detail_text)
    x["job_detail_text"] = str(x.get("job_detail_text") or x.get("jd_text") or "")

    X = pd.DataFrame([x])

    # บังคับ dtype อีกชั้น เพื่อกัน pandas แปลงเป็น float/object
    for c in CAT_COLS:
        if c in X.columns:
            X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0).astype("int64")

    created_at = utc_now_iso()

    results = []
    missing = []

    # Collect selected_track if provided
    selected_track = getattr(inp, "selected_track", "") or ""

    for k, _folder in MODEL_REGISTRY:
        try:
            bundle = get_model_bundle(k)
            r = _predict_with_bundle(bundle, X, x, created_at, selected_track=selected_track)
            results.append(r)
        except HTTPException as e:
            missing.append({"model_key": k, "detail": e.detail})
        except Exception as e:
            missing.append({"model_key": k, "detail": str(e)})

    if not results:
        raise HTTPException(
            status_code=503,
            detail="No models available to predict. Please ensure model artifacts exist under app/model_artifacts/model-v*/job_family_model.joblib"
        )

    # CHANGED: persist run + answers into new tables
    # Prefer storing the v2.0 result if present
    picked = None
    for r in results:
        if r.get("model_key") == "v2.0":
            picked = r
            break
    if not picked:
        picked = results[0]

    # prepare answers: store all fields from `x` except job_detail_text and internal
    answers = []
    for kkk, vvv in x.items():
        if kkk in ("job_detail_text", "jd_text"):
            continue
        answers.append({
            "question_key": kkk,
            "question_text": kkk,
            "answer_value": str(vvv)
        })

    # CHANGED: store confidence_percent in DB and normalize topk probabilities to percent for storage
    try:
        conf_pct = picked.get("confidence_percent")
        if conf_pct is None:
            conf_pct = float(picked.get("confidence") or 0.0) * 100.0
        conf_pct = float(conf_pct)
    except Exception:
        conf_pct = 0.0

    # normalize topk for storage as percent (0..100)
    stored_topk = []
    for it in (picked.get("probabilities") or []):
        try:
            p = float(it.get("prob") or 0.0)
        except Exception:
            p = 0.0
        if p <= 1.0:
            p = p * 100.0
        stored_topk.append({"id": it.get("id"), "label": it.get("label"), "prob": p})

    run_id = insert_run(
        created_at=created_at,
        model_version=picked.get("model_version") or "",
        selected_track=selected_track,
        job_detail_text=str(x.get("job_detail_text") or x.get("jd_text") or ""),
        predicted_id=int(picked.get("predicted_id") or -1),
        predicted_label=str(picked.get("predicted_label") or ""),
        topk_json=json.dumps(stored_topk, ensure_ascii=False),
        confidence=conf_pct,
    )

    # insert answers
    insert_answers(run_id, answers)

    return {
        "created_at": created_at,
        "results": results,
        "saved_run_id": run_id,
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
    # Respect UI language (from query param or cookie). Default to Thai.
    lang = (request.query_params.get("lang") or request.cookies.get("lang") or "th").lower()

    # Parse topk only if explicitly enabled (keeps UI payload smaller and avoids rendering debug info)
    for r in rows:
        if INCLUDE_TOPK:
            try:
                tj = r.get("topk_json") or "[]"
                r["topk"] = json.loads(tj) if isinstance(tj, str) else (tj or [])
            except Exception:
                r["topk"] = []
        else:
            # hide topk from UI payload
            r["topk"] = []

        # ensure predicted_label present (try DB first, fallback to topk if allowed)
        if not r.get("predicted_label") and r.get("topk"):
            try:
                r["predicted_label"] = r["topk"][0].get("label")
            except Exception:
                r["predicted_label"] = ""

        # ensure confidence field present (pull from DB if exists, else fallback to topk)
        try:
            conf = r.get("confidence")
            if conf is None:
                # fallback from topk[0]
                if r.get("topk") and len(r.get("topk")) > 0:
                    p = r.get("topk")[0].get("prob") or 0
                    try:
                        pf = float(p)
                    except Exception:
                        pf = 0.0
                    if pf <= 1.0:
                        conf = pf * 100.0
                    else:
                        conf = pf
                else:
                    conf = 0.0
            r["confidence"] = float(conf)
        except Exception:
            r["confidence"] = 0.0

    total = count_predictions()
    return templates.TemplateResponse("history.html", {
        "request": request,
        "active": "history",
        "model_version": bundle["model_version"],
        "rows": rows,
        "lang": lang,
        "total": total,
        "title": "History"
    })


@app.get("/history/{run_id}", response_class=HTMLResponse)
def ui_history_detail(request: Request, run_id: int):
    detail = get_run_detail(run_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Not found")
    bundle = get_model_bundle(DEFAULT_MODEL_KEY)
    # determine language preference from query or cookie (default Thai)
    lang = (request.query_params.get("lang") or request.cookies.get("lang") or "th").lower()

    # Enrich answers: attach display_question and a formatted answer based on lang using format_answer
    try:
        answers = detail.get("answers") or []
        for a in answers:
            qk = a.get("question_key")
            qtxt = a.get("question_text")
            # display question label: prefer Thai mapping when lang is Thai, else use question_text or key
            if lang.startswith("en"):
                a["display_question"] = qtxt or qk
            else:
                a["display_question"] = QUESTION_KEY_TO_TH.get(qk) or qtxt or qk
            # formatted answer (backend formatter)
            a["formatted_answer"] = format_answer(qk, a.get("answer_value"), lang)
        detail["answers"] = answers
    except Exception:
        # safe-ignore: do not break existing flow if anything unexpected
        pass

    # hide topk from UI unless enabled
    if not INCLUDE_TOPK:
        detail["topk"] = []
    return templates.TemplateResponse("history.html", {
        "request": request,
        "active": "history",
        "model_version": bundle["model_version"],
        "detail": detail,
        "lang": lang,
        "title": "History Detail"
    })

@app.post("/history/clear")
def ui_history_clear():
    clear_predictions()
    return RedirectResponse(url="/history", status_code=303)


@app.post("/history/{run_id}/delete")
def ui_history_delete(request: Request, run_id: int):
    # preserve lang query/cookie when redirecting back to history
    lang = (request.query_params.get("lang") or request.cookies.get("lang") or None)
    delete_prediction(run_id)
    url = "/history"
    if lang:
        url = f"/history?lang={lang}"
    return RedirectResponse(url=url, status_code=303)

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
