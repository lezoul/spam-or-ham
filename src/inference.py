"""Prédiction sur de nouveaux SMS à partir des modèles sauvegardés (utilisé par Streamlit)."""
from __future__ import annotations

import importlib.util
import time
from functools import lru_cache

import joblib
import pandas as pd

from . import config
from .preprocessing import preprocess


class SpamPredictor:
    def __init__(self):
        self.results = pd.read_csv(config.ARTIFACTS_DIR / "results.csv")
        self._tfidf = None
        self._bert = None
        self._encoder = None
        self._bert_scaler = None

    # --- chargement paresseux (BERT ~ 440 Mo : chargé seulement si nécessaire) ---
    @property
    def tfidf(self):
        if self._tfidf is None:
            self._tfidf = joblib.load(config.MODELS_DIR / "tfidf_vectorizer.joblib")
        return self._tfidf

    @property
    def bert(self):
        if self._bert is None:
            from .features import BertEmbedder
            self._bert = BertEmbedder()
        return self._bert

    def _load_encoder(self):
        if self._encoder is None:
            import keras
            d = config.MODELS_DIR / "autoencoder"
            self._encoder = keras.models.load_model(d / "encoder.keras")
            self._bert_scaler = joblib.load(d / "bert_scaler.joblib")

    @staticmethod
    @lru_cache(maxsize=64)
    def model(rep: str, algo: str, metric: str):
        return joblib.load(config.MODELS_DIR / rep / f"{algo}__{metric}.joblib")

    # --- représentations -----------------------------------------------------------
    def features(self, texts: list[str], rep: str):
        if rep == "tfidf":
            return self.tfidf.transform([preprocess(t, config.PREPROCESSING_METHOD) for t in texts])
        B = self.bert.encode(texts, verbose=False)
        if rep == "bert":
            return B
        self._load_encoder()
        return self._encoder.predict(self._bert_scaler.transform(B), verbose=0)

    def predict(self, text: str, rep: str, algo: str, metric: str) -> dict:
        t0 = time.perf_counter()
        X = self.features([text], rep)
        m = self.model(rep, algo, metric)
        proba = float(m.predict_proba(X)[0, 1]) if hasattr(m, "predict_proba") else float(m.predict(X)[0])
        label = int(m.predict(X)[0])
        return {"label": "spam" if label == 1 else "ham", "proba_spam": proba,
                "time_ms": 1000 * (time.perf_counter() - t0)}

    # --- sélection de modèles ------------------------------------------------------------
    def usable_results(self) -> pd.DataFrame:
        """Lignes de results.csv dont le modèle est réellement utilisable ici.

        En ligne (Streamlit Community Cloud), seuls les modèles TF-IDF sont déployés :
        BERT demande PyTorch (~2 Go) et les gros modèles (MLP TF-IDF, ~36 Mo) ne sont pas sur GitHub.
        """
        reps = available_representations()
        ok = [r in reps and model_exists(r, a, m) for r, a, m in
              zip(self.results["representation"], self.results["algorithm"], self.results["optimized_metric"])]
        return self.results[ok]

    def available(self) -> pd.DataFrame:
        return self.usable_results()[["representation", "algorithm", "optimized_metric"]].drop_duplicates()

    def best_per_representation(self, metric: str, usable_only: bool = True) -> pd.DataFrame:
        """Meilleur algorithme (score test sur la métrique choisie) pour chaque représentation."""
        df = self.usable_results() if usable_only else self.results
        df = df[df["optimized_metric"] == metric]
        idx = df.groupby("representation")[f"test_{metric}"].idxmax()
        return df.loc[idx].sort_values(f"test_{metric}", ascending=False)


def _installed(*packages: str) -> bool:
    return all(importlib.util.find_spec(p) is not None for p in packages)


def model_exists(rep: str, algo: str, metric: str) -> bool:
    return (config.MODELS_DIR / rep / f"{algo}__{metric}.joblib").exists()


def available_representations() -> list[str]:
    """Représentations utilisables : modèles présents ET bibliothèques installées."""
    reps = []
    if (config.MODELS_DIR / "tfidf_vectorizer.joblib").exists():
        reps.append("tfidf")
    bert_ok = _installed("torch", "transformers")
    if bert_ok and (config.MODELS_DIR / "bert").exists():
        reps.append("bert")
    if (bert_ok and _installed("keras") and (config.MODELS_DIR / "autoencoder" / "encoder.keras").exists()
            and (config.MODELS_DIR / "latent").exists()):
        reps.append("latent")
    return reps


def has_results() -> bool:
    return (config.ARTIFACTS_DIR / "results.csv").exists()


__all__ = ["SpamPredictor", "available_representations", "has_results", "model_exists"]
