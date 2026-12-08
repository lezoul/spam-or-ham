"""Métriques d'évaluation (classe positive = spam).

- précision : parmi les SMS signalés spam, combien le sont vraiment ?
- rappel    : parmi les vrais spams, combien sont détectés ?
- F1        : équilibre précision / rappel
- F0.5      : privilégie la précision (ne pas perdre un vrai message)
- F2        : privilégie le rappel (laisser passer le moins de spams possible)
L'accuracy est donnée à titre indicatif seulement : avec ~13 % de spam, un
modèle qui répond toujours « ham » obtient déjà ~87 %.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, fbeta_score, make_scorer, precision_score,
                             recall_score, roc_auc_score)

METRIC_LABELS = {"f1": "F1", "f2": "F2", "f0_5": "F0.5", "recall": "Rappel"}

SCORERS = {
    "f1": make_scorer(f1_score, zero_division=0),
    "f2": make_scorer(fbeta_score, beta=2, zero_division=0),
    "f0_5": make_scorer(fbeta_score, beta=0.5, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
}


def evaluate(y_true, y_pred, y_proba=None) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    res = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "f0_5": fbeta_score(y_true, y_pred, beta=0.5, zero_division=0),
        "f2": fbeta_score(y_true, y_pred, beta=2, zero_division=0),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    if y_proba is not None:
        res["roc_auc"] = roc_auc_score(y_true, y_proba)
        res["pr_auc"] = average_precision_score(y_true, y_proba)
    return {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in res.items()}
