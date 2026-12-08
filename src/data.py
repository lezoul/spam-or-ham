"""Partie 1 : chargement, présentation et qualité des données."""
from __future__ import annotations

import csv
import io
import urllib.request
import zipfile

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def download_dataset(force: bool = False) -> None:
    """Télécharge SMS Spam Collection depuis l'UCI (copie miroir en secours)."""
    config.ensure_dirs()
    if config.RAW_FILE.exists() and not force:
        return
    try:
        with urllib.request.urlopen(config.UCI_URL, timeout=30) as r:
            with zipfile.ZipFile(io.BytesIO(r.read())) as z:
                config.RAW_FILE.write_bytes(z.read("SMSSpamCollection"))
        print("Jeu de données téléchargé depuis l'UCI.")
    except Exception as exc:  # site UCI indisponible -> miroir
        print(f"UCI inaccessible ({exc}). Téléchargement depuis le miroir.")
        with urllib.request.urlopen(config.MIRROR_URL, timeout=30) as r:
            config.RAW_FILE.write_bytes(r.read())


def load_data() -> pd.DataFrame:
    """Retourne un DataFrame avec les colonnes label (ham/spam), text, y (0/1)."""
    download_dataset()
    df = pd.read_csv(
        config.RAW_FILE, sep="\t", header=None, names=["label", "text"],
        quoting=csv.QUOTE_NONE, encoding="utf-8",
    )
    df["y"] = (df["label"] == "spam").astype(int)
    return df


def quality_report(df: pd.DataFrame) -> dict:
    """Identifie les problèmes de qualité : manquants, doublons, déséquilibre, bruit."""
    text = df["text"].fillna("")
    n_dup = int(df.duplicated(subset=["text"]).sum())
    dup_conflicts = int(
        df[df.duplicated("text", keep=False)].groupby("text")["label"].nunique().gt(1).sum()
    )
    return {
        "n_messages": len(df),
        "valeurs_manquantes": int(df.isna().sum().sum()),
        "textes_vides": int((text.str.strip() == "").sum()),
        "doublons_exacts": n_dup,
        "pct_doublons": round(100 * n_dup / len(df), 2),
        "doublons_etiquettes_contradictoires": dup_conflicts,
        "repartition": df["label"].value_counts().to_dict(),
        "pct_spam": round(100 * df["y"].mean(), 2),
        "sms_avec_url": int(text.str.contains(r"http|www\.", case=False).sum()),
        "sms_avec_numero_tel": int(text.str.contains(r"\d{5,}").sum()),
        "sms_avec_entites_html": int(text.str.contains(r"&lt;|&gt;|&amp;").sum()),
        "sms_non_ascii": int(text.map(lambda s: any(ord(c) > 127 for c in s)).sum()),
    }


def add_text_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute des statistiques descriptives par SMS (longueur, mots, majuscules...)."""
    out = df.copy()
    t = out["text"]
    out["n_chars"] = t.str.len()
    out["n_words"] = t.str.split().str.len()
    out["n_digits"] = t.str.count(r"\d")
    out["pct_upper"] = t.map(lambda s: sum(c.isupper() for c in s) / max(len(s), 1))
    out["n_exclam"] = t.str.count("!")
    return out


def clean_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Supprime les doublons exacts (si data.drop_duplicates est vrai dans config.yaml) : sinon un même SMS peut se retrouver à la fois
    dans l'entraînement et dans le test (fuite de données, scores surestimés)."""
    if not config.DROP_DUPLICATES:
        return df.reset_index(drop=True)
    return df.drop_duplicates(subset=["text"]).reset_index(drop=True)


def split(df: pd.DataFrame):
    """Découpage stratifié train/test (même proportion de spam des deux côtés)."""
    return train_test_split(
        df, test_size=config.TEST_SIZE, stratify=df["y"], random_state=config.SEED
    )
