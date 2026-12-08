"""Partie 5 : réduction de dimension des embeddings BERT avec un autoencodeur.

Architecture (même principe que l'autoencodeur MNIST du cours 9) :
    768 -> 384 -> 128 -> 32 (espace latent) -> 128 -> 384 -> 768

Différences avec MNIST et pourquoi :
- Les embeddings BERT sont des réels non bornés (pas des pixels dans [0, 1]).
  On les standardise, et la couche de sortie est linéaire (pas sigmoïde).
- L'espace latent est linéaire : une ReLU peut « éteindre » des dimensions
  (neurones morts), ce qui gaspillerait une partie des 32 caractéristiques.
- Un léger Dropout et l'EarlyStopping limitent le surapprentissage
  (environ 4 400 SMS d'entraînement pour près de 700 000 poids).
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.preprocessing import StandardScaler

from . import config  # importe aussi src/__init__ -> KERAS_BACKEND=torch


def build_autoencoder(input_dim: int, hidden=config.AE_HIDDEN, latent_dim: int = config.AE_LATENT_DIM,
                      dropout: float = config.AE_DROPOUT, lr: float = config.AE_LR):
    import keras
    from keras import layers, models

    keras.utils.set_random_seed(config.SEED)

    input_layer = layers.Input(shape=(input_dim,), name="entree_bert")
    x = input_layer
    for i, units in enumerate(hidden):                     # encodeur
        x = layers.Dense(units, activation="relu", name=f"enc_{i + 1}")(x)
        x = layers.Dropout(dropout)(x)
    latent = layers.Dense(latent_dim, activation="linear", name="latent")(x)
    x = latent
    for i, units in enumerate(reversed(hidden)):           # décodeur (symétrique)
        x = layers.Dense(units, activation="relu", name=f"dec_{i + 1}")(x)
    output_layer = layers.Dense(input_dim, activation="linear", name="reconstruction")(x)

    autoencoder = models.Model(input_layer, output_layer, name="autoencodeur")
    encoder = models.Model(input_layer, latent, name="encodeur")
    autoencoder.compile(optimizer=keras.optimizers.Adam(lr), loss="mse")
    return autoencoder, encoder


def train_autoencoder(X_train: np.ndarray, X_test: np.ndarray, verbose: int = 0):
    """Standardise, entraîne et évalue l'autoencodeur. Retourne un dictionnaire."""
    import keras

    scaler = StandardScaler().fit(X_train)
    Xtr, Xte = scaler.transform(X_train), scaler.transform(X_test)

    autoencoder, encoder = build_autoencoder(Xtr.shape[1])
    early = keras.callbacks.EarlyStopping(monitor="val_loss", patience=config.AE_PATIENCE,
                                          restore_best_weights=True)
    reduce = keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5)
    t0 = time.perf_counter()
    history = autoencoder.fit(
        Xtr, Xtr,                       # entrée = cible
        epochs=config.AE_EPOCHS, batch_size=config.AE_BATCH_SIZE,
        validation_split=0.1, shuffle=True, callbacks=[early, reduce], verbose=verbose,
    )
    train_time = time.perf_counter() - t0

    recon_te = autoencoder.predict(Xte, verbose=0)
    recon_tr = autoencoder.predict(Xtr, verbose=0)
    t1 = time.perf_counter()
    Z_train = encoder.predict(Xtr, verbose=0)
    Z_test = encoder.predict(Xte, verbose=0)
    encode_time = time.perf_counter() - t1

    return {
        "autoencoder": autoencoder, "encoder": encoder, "scaler": scaler,
        "history": history.history, "train_time": train_time, "encode_time": encode_time,
        "Z_train": Z_train, "Z_test": Z_test,
        "metrics": reconstruction_metrics(Xtr, recon_tr, Xte, recon_te),
        "epochs_run": len(history.history["loss"]),
    }


def reconstruction_metrics(Xtr, recon_tr, Xte, recon_te) -> dict:
    """MSE et part de variance reconstruite (R²) sur train et test.
    Comme les données sont standardisées (variance 1 par dimension),
    une MSE de 0.2 veut dire qu'environ 80 % de la variance est reconstruite."""
    def r2(X, R):
        return 1 - ((X - R) ** 2).sum() / ((X - X.mean(0)) ** 2).sum()

    per_sms = ((Xte - recon_te) ** 2).mean(axis=1)
    cos = (Xte * recon_te).sum(1) / (np.linalg.norm(Xte, axis=1) * np.linalg.norm(recon_te, axis=1))
    return {
        "mse_train": float(((Xtr - recon_tr) ** 2).mean()),
        "mse_test": float(per_sms.mean()),
        "r2_train": float(r2(Xtr, recon_tr)),
        "r2_test": float(r2(Xte, recon_te)),
        "cosinus_moyen_test": float(cos.mean()),
        "mse_test_par_sms": per_sms,
    }


def pca_baseline(X_train, X_test, n_components: int = config.AE_LATENT_DIM) -> dict:
    """Référence linéaire : ACP avec le même nombre de dimensions que l'espace latent."""
    from sklearn.decomposition import PCA

    scaler = StandardScaler().fit(X_train)
    Xtr, Xte = scaler.transform(X_train), scaler.transform(X_test)
    pca = PCA(n_components=n_components, random_state=config.SEED).fit(Xtr)
    recon = pca.inverse_transform(pca.transform(Xte))
    return {
        "mse_test": float(((Xte - recon) ** 2).mean()),
        "variance_expliquee": float(pca.explained_variance_ratio_.sum()),
    }


def save_autoencoder(result: dict) -> None:
    import joblib

    d = config.MODELS_DIR / "autoencoder"
    d.mkdir(parents=True, exist_ok=True)
    result["encoder"].save(d / "encoder.keras")
    result["autoencoder"].save(d / "autoencoder.keras")
    joblib.dump(result["scaler"], d / "bert_scaler.joblib")


def load_autoencoder(X_train: np.ndarray, X_test: np.ndarray) -> dict:
    """Recharge l'autoencodeur sauvegardé (même structure que train_autoencoder),
    pour ne pas le réentraîner si les classifieurs ont déjà été entraînés dessus."""
    import json

    import joblib
    import keras

    d = config.MODELS_DIR / "autoencoder"
    autoencoder = keras.models.load_model(d / "autoencoder.keras")
    encoder = keras.models.load_model(d / "encoder.keras")
    scaler = joblib.load(d / "bert_scaler.joblib")
    Xtr, Xte = scaler.transform(X_train), scaler.transform(X_test)
    saved = json.loads((config.ARTIFACTS_DIR / "ae_metrics.json").read_text())
    history = json.loads((config.ARTIFACTS_DIR / "ae_history.json").read_text())
    return {
        "autoencoder": autoencoder, "encoder": encoder, "scaler": scaler, "history": history,
        "train_time": saved["train_time"], "encode_time": 0.0,
        "Z_train": encoder.predict(Xtr, verbose=0), "Z_test": encoder.predict(Xte, verbose=0),
        "metrics": reconstruction_metrics(Xtr, autoencoder.predict(Xtr, verbose=0),
                                          Xte, autoencoder.predict(Xte, verbose=0)),
        "epochs_run": saved["epochs_run"],
    }
