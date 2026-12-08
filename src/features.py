"""Parties 3 et 4 : représentations numériques TF-IDF et embeddings BERT."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from . import config
from .preprocessing import bert_light_clean


# --- Partie 3 : TF-IDF -----------------------------------------------------------
def build_tfidf(train_corpus, test_corpus, **overrides):
    """Ajuste le TF-IDF sur l'entraînement seulement (évite la fuite de données)."""
    params = {**config.TFIDF_PARAMS, **overrides}
    vec = TfidfVectorizer(**params)
    t0 = time.perf_counter()
    X_train = vec.fit_transform(train_corpus)
    X_test = vec.transform(test_corpus)
    elapsed = time.perf_counter() - t0
    return vec, X_train, X_test, elapsed


def tfidf_summary(vec, X) -> dict:
    n_docs, n_terms = X.shape
    nnz = X.nnz
    vocab = vec.get_feature_names_out()
    return {
        "n_documents": n_docs,
        "n_caracteristiques": n_terms,
        "n_unigrammes": int(sum(" " not in v for v in vocab)),
        "n_bigrammes": int(sum(" " in v for v in vocab)),
        "valeurs_non_nulles": nnz,
        "sparsite_pct": round(100 * (1 - nnz / (n_docs * n_terms)), 3),
        "termes_par_sms_moyen": round(nnz / n_docs, 2),
        "memoire_creuse_Mo": round((X.data.nbytes + X.indices.nbytes + X.indptr.nbytes) / 1e6, 2),
        "memoire_dense_Mo": round(n_docs * n_terms * 8 / 1e6, 2),
    }


def top_terms_by_class(vec, X, y, k: int = 20) -> pd.DataFrame:
    """Termes au poids TF-IDF moyen le plus élevé pour chaque classe."""
    vocab = vec.get_feature_names_out()
    y = np.asarray(y)
    rows = {}
    for label, name in [(0, "ham"), (1, "spam")]:
        mean = np.asarray(X[y == label].mean(axis=0)).ravel()
        idx = mean.argsort()[::-1][:k]
        rows[f"{name}_terme"] = vocab[idx]
        rows[f"{name}_poids"] = mean[idx].round(4)
    return pd.DataFrame(rows)


def idf_table(vec, k: int = 15) -> pd.DataFrame:
    vocab = vec.get_feature_names_out()
    idf = vec.idf_
    order = idf.argsort()
    return pd.DataFrame({
        "plus_frequents": vocab[order[:k]], "idf_min": idf[order[:k]].round(3),
        "plus_rares": vocab[order[-k:]], "idf_max": idf[order[-k:]].round(3),
    })


# --- Partie 4 : BERT -----------------------------------------------------------------
class BertEmbedder:
    """Extrait un vecteur de 768 dimensions par SMS avec un BERT préentraîné (gelé)."""

    def __init__(self, model_name: str = config.BERT_MODEL, max_len: int = config.BERT_MAX_LEN,
                 pooling: str = config.BERT_POOLING, device: str | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        self.max_len = max_len
        self.pooling = pooling
        self.dim = self.model.config.hidden_size

    def token_lengths(self, texts) -> np.ndarray:
        """Nombre de tokens WordPiece par SMS (sert à choisir max_len)."""
        return np.array([len(self.tokenizer(bert_light_clean(t))["input_ids"]) for t in texts])

    def tokenize_example(self, text: str) -> list[str]:
        ids = self.tokenizer(bert_light_clean(text), truncation=True, max_length=self.max_len)["input_ids"]
        return self.tokenizer.convert_ids_to_tokens(ids)

    def _encode_batch(self, batch: list[str]) -> np.ndarray:
        torch = self.torch
        enc = self.tokenizer(batch, padding=True, truncation=True,
                             max_length=self.max_len, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            hidden = self.model(**enc).last_hidden_state          # (b, tokens, 768)
        if self.pooling == "cls":
            vec = hidden[:, 0]                                     # vecteur [CLS]
        else:                                                      # mean pooling
            mask = enc["attention_mask"].unsqueeze(-1).float()
            vec = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        return vec.cpu().numpy().astype(np.float32)

    def encode(self, texts, batch_size: int = config.BERT_BATCH_SIZE, verbose: bool = True,
               checkpoint_dir=None) -> np.ndarray:
        """Encode une liste de SMS. Les SMS sont triés par longueur (moins de padding,
        donc beaucoup plus rapide sur CPU). Avec checkpoint_dir, chaque lot est
        sauvegardé sur disque : en cas d'interruption, le calcul reprend où il s'était arrêté."""
        texts = [bert_light_clean(t) for t in texts]
        order = np.argsort([len(t) for t in texts], kind="stable")
        n_batches = (len(texts) + batch_size - 1) // batch_size
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        t0, done_now = time.perf_counter(), 0
        for b in range(n_batches):
            idx = order[b * batch_size:(b + 1) * batch_size]
            ckpt = checkpoint_dir / f"lot_{b:05d}.npy" if checkpoint_dir else None
            if ckpt is not None and ckpt.exists():
                out[idx] = np.load(ckpt)
                continue
            out[idx] = self._encode_batch([texts[i] for i in idx])
            if ckpt is not None:
                np.save(ckpt, out[idx])
            done_now += 1
            if verbose and (b % 10 == 0 or b == n_batches - 1):
                rate = (time.perf_counter() - t0) / done_now
                print(f"  BERT : lot {b + 1}/{n_batches} "
                      f"(~{rate * (n_batches - b - 1) / 60:.1f} min restantes)", flush=True)
        return out


def bert_features(train_texts, test_texts, cache: bool = True):
    """Embeddings BERT train/test, mis en cache dans artifacts/ (calcul coûteux).
    Les lots sont sauvegardés au fur et à mesure dans artifacts/bert_lots/ :
    relancer le script après une interruption reprend le calcul."""
    import shutil

    config.ensure_dirs()
    f_train = config.ARTIFACTS_DIR / "bert_train.npy"
    f_test = config.ARTIFACTS_DIR / "bert_test.npy"
    f_time = config.ARTIFACTS_DIR / "bert_time.txt"
    if cache and f_train.exists() and f_test.exists() and f_time.exists():
        X_tr, X_te = np.load(f_train), np.load(f_test)
        if len(X_tr) == len(train_texts) and len(X_te) == len(test_texts):
            return X_tr, X_te, float(f_time.read_text())
    lots = config.ARTIFACTS_DIR / "bert_lots"
    (lots / "train").mkdir(parents=True, exist_ok=True)
    (lots / "test").mkdir(parents=True, exist_ok=True)
    emb = BertEmbedder()
    t0 = time.perf_counter()
    print(f"BERT train ({len(train_texts)} SMS) :", flush=True)
    X_tr = emb.encode(list(train_texts), checkpoint_dir=lots / "train")
    print(f"BERT test ({len(test_texts)} SMS) :", flush=True)
    X_te = emb.encode(list(test_texts), checkpoint_dir=lots / "test")
    elapsed = time.perf_counter() - t0
    np.save(f_train, X_tr)
    np.save(f_test, X_te)
    f_time.write_text(str(elapsed))
    shutil.rmtree(lots, ignore_errors=True)
    return X_tr, X_te, elapsed


def dense_summary(X: np.ndarray) -> dict:
    norms = np.linalg.norm(X, axis=1)
    return {
        "forme": X.shape,
        "sparsite_pct": round(100 * float((X == 0).mean()), 3),
        "moyenne": round(float(X.mean()), 4),
        "ecart_type": round(float(X.std()), 4),
        "min": round(float(X.min()), 4),
        "max": round(float(X.max()), 4),
        "norme_L2_moyenne": round(float(norms.mean()), 3),
        "memoire_Mo": round(X.nbytes / 1e6, 2),
    }
