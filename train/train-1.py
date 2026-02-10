"""
Training script for Dataset 15 (job_description_synthetic).
Creates model + metrics + graphs in app/model_artifacts/model-v1.0
"""
from __future__ import annotations

import sys
import json
import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ✅ ทำให้รัน python .\train\train.py แล้ว import app.* ได้
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ml_components import TextSelector, clean_text

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report


def make_text_pipe(col: str):
    return Pipeline([
        ("select", TextSelector(col)),
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=40000,
            preprocessor=clean_text,
        )),
    ])


def save_confusion_matrix_png(cm: np.ndarray, class_names: list[str], out_path: Path):
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.colorbar()
    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=45, ha="right")
    plt.yticks(ticks, class_names)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, str(int(cm[i, j])),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black"
            )

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


def save_per_class_f1_png(report_dict: dict, class_names: list[str], out_path: Path):
    f1s = [report_dict[name]["f1-score"] for name in class_names]
    plt.figure(figsize=(9, 4.5))
    plt.bar(class_names, f1s)
    plt.title("Per-class F1-score")
    plt.ylabel("F1-score")
    plt.xticks(rotation=30, ha="right")
    plt.ylim(0.0, 1.0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


def main():
    data_path = ROOT_DIR / "15.job_description_synthetic.csv"
    df = pd.read_csv(data_path)

    target = "job_family"
    X = df.drop(columns=[target])
    y = df[target].astype(int)

    text_col = "jd_text"
    cat_cols = ["seniority", "contract_type", "region_code", "remote_flag", "edu_min", "lang_req"]
    num_cols = [c for c in X.columns if c not in cat_cols + [text_col]]

    label_map = {
        0: "Software",
        1: "Data",
        2: "Design",
        3: "Sales",
        4: "Marketing",
        5: "Operations",
    }
    class_ids = sorted(label_map.keys())
    class_names = [label_map[i] for i in class_ids]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    preprocess = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", StandardScaler(), num_cols),
        ("text", make_text_pipe(text_col), [text_col]),
    ], remainder="drop")

    clf = LogisticRegression(max_iter=3000, class_weight="balanced")
    model = Pipeline([("preprocess", preprocess), ("clf", clf)])
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro")),
        "errors": int((y_pred != y_test).sum()),
    }

    cm = confusion_matrix(y_test, y_pred, labels=class_ids)
    report_dict = classification_report(
        y_test, y_pred,
        labels=class_ids,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    # ✅ เปลี่ยนให้ชี้ไปที่ model-v1.0
    out_dir = ROOT_DIR / "app" / "model_artifacts" / "model-v1.0"
    out_dir.mkdir(parents=True, exist_ok=True)

    artifact = {
        "model": model,
        "label_map": label_map,
        "model_version": "model-v1.0",
    }
    joblib.dump(artifact, out_dir / "job_family_model.joblib")

    trained_at_utc = datetime.datetime.now(datetime.UTC).isoformat().replace("+00:00", "Z")
    metadata = {
        "model_version": artifact["model_version"],
        "trained_at_utc": trained_at_utc,
        "dataset": "15.job_description_synthetic.csv",
        "metrics": metrics,
    }

    (out_dir / "model_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "classification_report.json").write_text(json.dumps(report_dict, ensure_ascii=False, indent=2), encoding="utf-8")

    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_df.to_csv(out_dir / "confusion_matrix.csv", encoding="utf-8-sig", index=True)

    save_confusion_matrix_png(cm, class_names, out_dir / "confusion_matrix.png")
    save_per_class_f1_png(report_dict, class_names, out_dir / "per_class_f1.png")

    # error examples
    mis_idx = np.where(y_pred != y_test.values)[0]
    examples = []
    if len(mis_idx) > 0:
        take = mis_idx[: min(30, len(mis_idx))]
        X_test_reset = X_test.reset_index(drop=True)
        y_test_reset = y_test.reset_index(drop=True)
        for i in take:
            row = X_test_reset.loc[int(i)].to_dict()
            true_id = int(y_test_reset.loc[int(i)])
            pred_id = int(y_pred[int(i)])
            examples.append({
                "true_id": true_id,
                "true_label": label_map.get(true_id, str(true_id)),
                "pred_id": pred_id,
                "pred_label": label_map.get(pred_id, str(pred_id)),
                "input": row,
            })

    (out_dir / "error_examples.json").write_text(
        json.dumps({"error_examples": examples}, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("DONE. metrics =", metrics)
    print("Saved artifacts to:", str(out_dir))


if __name__ == "__main__":
    main()
