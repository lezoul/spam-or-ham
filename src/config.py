"""Lecture de config.yaml : expose les paramètres sous forme de constantes.

Les autres modules font `from . import config` puis `config.SEED`, etc.
Pour utiliser un autre fichier : variable d'environnement SPAM_CONFIG=chemin.yaml
"""
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = Path(os.environ.get("SPAM_CONFIG", ROOT / "config.yaml"))
CFG = yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8"))

# --- Chemins -----------------------------------------------------------------
DATA_DIR = ROOT / CFG["paths"]["data_dir"]
ARTIFACTS_DIR = ROOT / CFG["paths"]["artifacts_dir"]
MODELS_DIR = ROOT / CFG["paths"]["models_dir"]
FIGURES_DIR = ARTIFACTS_DIR / "figures"
RAW_FILE = DATA_DIR / "SMSSpamCollection"

# --- Données ---------------------------------------------------------------------
UCI_URL = CFG["data"]["uci_url"]
MIRROR_URL = CFG["data"]["mirror_url"]
TEST_SIZE = CFG["data"]["test_size"]
DROP_DUPLICATES = CFG["data"]["drop_duplicates"]
SEED = CFG["seed"]

PREPROCESSING_METHOD = CFG["preprocessing"]["method"]

# --- TF-IDF -------------------------------------------------------------------------
TFIDF_PARAMS = {**CFG["tfidf"], "ngram_range": tuple(CFG["tfidf"]["ngram_range"])}

# --- BERT -----------------------------------------------------------------------------
BERT_MODEL = CFG["bert"]["model_name"]
BERT_MAX_LEN = CFG["bert"]["max_len"]
BERT_BATCH_SIZE = CFG["bert"]["batch_size"]
BERT_POOLING = CFG["bert"]["pooling"]

# --- Autoencodeur ------------------------------------------------------------------------
_ae = CFG["autoencoder"]
AE_HIDDEN = tuple(_ae["hidden"])
AE_LATENT_DIM = _ae["latent_dim"]
AE_DROPOUT = _ae["dropout"]
AE_EPOCHS = _ae["epochs"]
AE_BATCH_SIZE = _ae["batch_size"]
AE_LR = _ae["learning_rate"]
AE_PATIENCE = _ae["patience"]

# --- Entraînement / Optuna -----------------------------------------------------------------
_tr = CFG["training"]
REPRESENTATIONS = _tr["representations"]
ALGORITHMS = _tr["algorithms"]
OPT_METRICS = _tr["metrics"]
N_TRIALS = _tr["n_trials"]
OPTUNA_MODE = _tr.get("optuna_mode", "multi")
CV_FOLDS = _tr["cv_folds"]
N_JOBS = _tr["n_jobs"]

# --- MLflow --------------------------------------------------------------------------------
_uri = CFG["mlflow"]["tracking_uri"]
if _uri.startswith("sqlite:///") and not _uri.startswith("sqlite:////") and ":" not in _uri[10:12]:
    _uri = f"sqlite:///{(ROOT / _uri[10:]).as_posix()}"   # relatif -> absolu
MLFLOW_TRACKING_URI = _uri
MLFLOW_EXPERIMENT = CFG["mlflow"]["experiment"]
MLFLOW_ARTIFACTS = (ROOT / "mlruns").as_uri()


def ensure_dirs() -> None:
    for d in (DATA_DIR, ARTIFACTS_DIR, MODELS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
