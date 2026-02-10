from __future__ import annotations
from sklearn.base import BaseEstimator, TransformerMixin

def clean_text(s: str) -> str:
    return " ".join(str(s).lower().split())

class TextSelector(BaseEstimator, TransformerMixin):
    def __init__(self, col: str):
        self.col = col

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[self.col].fillna("").astype(str).values
