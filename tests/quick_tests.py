"""Quick test cases to validate track gating and text influence.

# ADDED: quick unit-like tests (run as script)
"""
from app import ml_components
import numpy as np


class DummyModel:
    def __init__(self, probs, classes=None):
        self._probs = np.asarray(probs, dtype=float)
        self.classes_ = classes or list(range(len(self._probs)))

    def predict_proba(self, X):
        return [self._probs.tolist()]

    def predict(self, X):
        return [self.classes_[int(np.argmax(self._probs))]]


def make_bundle(probs):
    classes = [0,1,2,3,4,5]
    label_map = {0: "Software", 1: "Data", 2: "Design", 3: "Sales", 4: "Marketing", 5: "Ops"}
    model = DummyModel(probs, classes=classes)
    return {"model": model, "label_map": label_map, "model_key": "v2.0", "model_version": "v2.0"}


def run_case(case_no, bundle, job_text, selected_track, p_text_override=None):
    # monkeypatch _get_p_text
    orig = ml_components._get_p_text
    if p_text_override is not None:
        ml_components._get_p_text = lambda jd, classes: p_text_override
    try:
        res = ml_components.ensemble_predict(bundle=bundle, X=None, job_detail_text=job_text, selected_track=selected_track)
    finally:
        ml_components._get_p_text = orig
    print(f"Case {case_no}: selected_track={selected_track}, job_text_len={len(job_text or '')} -> predicted_id={res['predicted_id']}, label={res['probabilities'][0]['label'] if res['probabilities'] else 'N/A'}")
    return res


if __name__ == '__main__':
    ml_components.DEBUG = True

    # Case 1: selected_track=design, job_detail_text mentions UX/UI -> expect Design
    b1 = make_bundle([0.6, 0.05, 0.25, 0.03, 0.03, 0.04])
    # p_text strong on design
    p_text1 = np.array([0.01,0.01,0.9,0.01,0.01,0.06])
    r1 = run_case(1, b1, "UX/UI designer, prototyping, Figma", "design", p_text_override=p_text1)
    assert int(r1['predicted_id']) == 2, "Case1 failed: expected Design"

    # Case 2: selected_track=design, job_detail_text empty -> enforce gating to design
    b2 = make_bundle([0.7, 0.05, 0.2, 0.03, 0.01, 0.01])
    r2 = run_case(2, b2, "", "design", p_text_override=None)
    assert int(r2['predicted_id']) == 2, "Case2 failed: expected Design via gating"

    # Case 3: selected_track=software, job_detail_text talks about API/backend -> expect Software
    b3 = make_bundle([0.2, 0.2, 0.2, 0.2, 0.1, 0.1])
    p_text3 = np.array([0.85,0.03,0.02,0.03,0.03,0.04])
    r3 = run_case(3, b3, "Develop APIs, backend services, Python", "software", p_text_override=p_text3)
    assert int(r3['predicted_id']) == 0, "Case3 failed: expected Software"

    print("All quick tests passed.")
