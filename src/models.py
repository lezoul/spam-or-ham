"""Partie 6 : algorithmes de classification et espaces de recherche Optuna.

Chaque fonction reçoit un `trial` Optuna et la représentation ("tfidf", "bert",
"latent") et retourne un estimateur scikit-learn prêt à entraîner. Le même code
sert à la recherche (optuna.Trial) et au réentraînement final (optuna.trial.FixedTrial).
"""
from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB, GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from .config import SEED

ALGO_LABELS = {
    "logreg": "Régression logistique",
    "linear_svm": "SVM linéaire",
    "naive_bayes": "Naive Bayes",
    "knn": "K plus proches voisins",
    "decision_tree": "Arbre de décision",
    "random_forest": "Forêt aléatoire",
    "xgboost": "XGBoost",
    "mlp": "Perceptron multicouche",
}

REP_LABELS = {"tfidf": "TF-IDF", "bert": "BERT", "latent": "Autoencodeur (latent)"}


def _dense(rep: str) -> bool:
    return rep != "tfidf"


def _scaled(rep: str, model):
    """Les vecteurs denses (BERT, latent) sont standardisés pour les modèles
    sensibles à l'échelle. Le TF-IDF est déjà normalisé (L2) et creux."""
    return make_pipeline(StandardScaler(), model) if _dense(rep) else model


def logreg(trial, rep):
    model = LogisticRegression(
        C=trial.suggest_float("C", 1e-3, 1e3, log=True),
        class_weight=trial.suggest_categorical("class_weight", [None, "balanced"]),
        max_iter=3000, solver="liblinear", random_state=SEED,
    )
    return _scaled(rep, model)


def linear_svm(trial, rep):
    svm = LinearSVC(
        C=trial.suggest_float("C", 1e-3, 1e2, log=True),
        class_weight=trial.suggest_categorical("class_weight", [None, "balanced"]),
        max_iter=10000, random_state=SEED,
    )
    # Calibration -> probabilités (utile pour l'interface Streamlit)
    return _scaled(rep, CalibratedClassifierCV(svm, cv=3))


def naive_bayes(trial, rep):
    if rep == "tfidf":   # fréquences positives -> NB multinomial / complément
        kind = trial.suggest_categorical("nb_type", ["multinomial", "complement"])
        alpha = trial.suggest_float("alpha", 1e-3, 5.0, log=True)
        return MultinomialNB(alpha=alpha) if kind == "multinomial" else ComplementNB(alpha=alpha)
    # vecteurs denses à valeurs réelles -> NB gaussien
    return GaussianNB(var_smoothing=trial.suggest_float("var_smoothing", 1e-12, 1e-1, log=True))


def knn(trial, rep):
    model = KNeighborsClassifier(
        n_neighbors=trial.suggest_int("n_neighbors", 1, 31, step=2),
        weights=trial.suggest_categorical("weights", ["uniform", "distance"]),
        metric=trial.suggest_categorical("metric", ["cosine", "euclidean"]),
        n_jobs=1,
    )
    return _scaled(rep, model)


def decision_tree(trial, rep):
    return DecisionTreeClassifier(
        max_depth=trial.suggest_int("max_depth", 3, 50),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 20),
        criterion=trial.suggest_categorical("criterion", ["gini", "entropy"]),
        class_weight=trial.suggest_categorical("class_weight", [None, "balanced"]),
        random_state=SEED,
    )


def random_forest(trial, rep):
    return RandomForestClassifier(
        n_estimators=trial.suggest_int("n_estimators", 100, 500, step=100),
        max_depth=trial.suggest_int("max_depth", 5, 60),
        max_features=trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 5),
        class_weight=trial.suggest_categorical("class_weight", [None, "balanced", "balanced_subsample"]),
        n_jobs=1, random_state=SEED,
    )


def xgboost(trial, rep):
    return XGBClassifier(
        n_estimators=trial.suggest_int("n_estimators", 100, 600, step=100),
        max_depth=trial.suggest_int("max_depth", 3, 10),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
        scale_pos_weight=trial.suggest_float("scale_pos_weight", 1.0, 8.0),  # ~6.5 = ratio ham/spam
        tree_method="hist", eval_metric="logloss", n_jobs=1, random_state=SEED,
    )


MLP_LAYERS = {"64": (64,), "128": (128,), "256": (256,), "128-64": (128, 64), "256-128": (256, 128)}


def mlp(trial, rep):
    model = MLPClassifier(
        hidden_layer_sizes=MLP_LAYERS[trial.suggest_categorical("layers", list(MLP_LAYERS))],
        alpha=trial.suggest_float("alpha", 1e-6, 1e-1, log=True),
        learning_rate_init=trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
        early_stopping=True, max_iter=300, random_state=SEED,
    )
    return _scaled(rep, model)


REGISTRY = {
    "logreg": logreg, "linear_svm": linear_svm, "naive_bayes": naive_bayes, "knn": knn,
    "decision_tree": decision_tree, "random_forest": random_forest, "xgboost": xgboost, "mlp": mlp,
}


def build(algo: str, trial, rep: str):
    return REGISTRY[algo](trial, rep)
