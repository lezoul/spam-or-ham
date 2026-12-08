"""Pipeline complet : données -> représentations -> Optuna -> MLflow -> modèles.

Utilisation (depuis la racine du projet) :
    python -m src.train                       # tout, selon config.yaml
    python -m src.train --n-trials 5          # rapide
    python -m src.train --reps tfidf --algos logreg naive_bayes
Suivi des expériences :
    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
from __future__ import annotations

import argparse
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd

from . import config
from .data import clean_duplicates, load_data, split
from .metrics import METRIC_LABELS, SCORERS, evaluate
from .models import build
from .preprocessing import PREPROCESSING_VERSION, preprocess_corpus

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


# --------------------------------------------------------------------------------
# 1. Données
# --------------------------------------------------------------------------------
def prepare_data(verbose: bool = True):
    """Charge, déduplique, découpe et prétraite. Résultat mis en cache."""
    config.ensure_dirs()
    cache = config.ARTIFACTS_DIR / f"dataset_{config.PREPROCESSING_METHOD}_v{PREPROCESSING_VERSION}.joblib"
    if cache.exists():
        return joblib.load(cache)
    df = clean_duplicates(load_data())
    train_df, test_df = split(df)
    if verbose:
        print(f"Prétraitement de {len(df)} SMS en cours…", flush=True)
    t0 = time.perf_counter()
    train_df = train_df.assign(clean=preprocess_corpus(train_df["text"], config.PREPROCESSING_METHOD))
    test_df = test_df.assign(clean=preprocess_corpus(test_df["text"], config.PREPROCESSING_METHOD))
    prep_time = time.perf_counter() - t0
    if verbose:
        print(f"Données : {len(train_df)} train / {len(test_df)} test, prétraitement {prep_time:.1f} s")
    out = {"train": train_df, "test": test_df, "prep_time": prep_time}
    joblib.dump(out, cache)
    return out


# --------------------------------------------------------------------------------
# 2. Représentations
# --------------------------------------------------------------------------------
def build_representations(data: dict, reps=None, verbose: bool = True) -> dict:
    """Retourne {rep: {"X_train", "X_test", "n_features", "extraction_time"}}."""
    from .features import bert_features, build_tfidf

    reps = reps or config.REPRESENTATIONS
    train, test = data["train"], data["test"]
    out = {}
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if "tfidf" in reps:
        vec, Xtr, Xte, t = build_tfidf(train["clean"], test["clean"])
        joblib.dump(vec, config.MODELS_DIR / "tfidf_vectorizer.joblib")
        out["tfidf"] = dict(X_train=Xtr, X_test=Xte, n_features=Xtr.shape[1],
                            extraction_time=t + data["prep_time"])
        if verbose:
            print(f"TF-IDF : {Xtr.shape[1]} caractéristiques ({t:.1f} s)")

    if "bert" in reps or "latent" in reps:
        Btr, Bte, tb = bert_features(train["text"], test["text"])
        if verbose:
            print(f"BERT : {Btr.shape[1]} caractéristiques ({tb:.1f} s)")
        if "bert" in reps:
            out["bert"] = dict(X_train=Btr, X_test=Bte, n_features=Btr.shape[1], extraction_time=tb)
        if "latent" in reps:
            out["latent"] = latent_features(Btr, Bte, tb, verbose)
    return out


def latent_features(Btr, Bte, bert_time: float, verbose: bool = True) -> dict:
    """Entraîne (ou recharge depuis le cache) l'autoencodeur -> représentations latentes."""
    from .autoencoder import train_autoencoder

    cache = config.ARTIFACTS_DIR / "latent.joblib"
    if cache.exists() and (config.MODELS_DIR / "autoencoder" / "encoder.keras").exists():
        res = joblib.load(cache)
        if len(res["Z_train"]) == len(Btr):
            return res["out"]
    ae = train_autoencoder(Btr, Bte)
    if verbose:
        m = ae["metrics"]
        print(f"Autoencodeur : {ae['epochs_run']} époques, MSE test {m['mse_test']:.4f}, "
              f"R² test {m['r2_test']:.3f}")
    return save_latent(ae, bert_time)


def save_latent(ae: dict, bert_time: float) -> dict:
    """Sauvegarde l'autoencodeur, son historique et les représentations latentes."""
    from .autoencoder import save_autoencoder

    save_autoencoder(ae)
    m = {k: v for k, v in ae["metrics"].items() if k != "mse_test_par_sms"}
    (config.ARTIFACTS_DIR / "ae_history.json").write_text(json.dumps(ae["history"], default=float))
    (config.ARTIFACTS_DIR / "ae_metrics.json").write_text(
        json.dumps({**m, "train_time": ae["train_time"], "epochs_run": ae["epochs_run"]}, indent=2))
    out = dict(X_train=ae["Z_train"], X_test=ae["Z_test"], n_features=ae["Z_train"].shape[1],
               extraction_time=bert_time + ae["train_time"] + ae["encode_time"])
    joblib.dump({"Z_train": ae["Z_train"], "out": out}, config.ARTIFACTS_DIR / "latent.joblib")
    return out


# --------------------------------------------------------------------------------
# 3. Optuna
# --------------------------------------------------------------------------------
def _cv_scores(algo, trial, rep, X, y, metrics):
    from sklearn.model_selection import StratifiedKFold, cross_validate

    model = build(algo, trial, rep)
    cv = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=config.SEED)
    res = cross_validate(model, X, y, cv=cv, n_jobs=config.N_JOBS,
                         scoring={m: SCORERS[m] for m in metrics}, error_score="raise")
    return [float(np.mean(res[f"test_{m}"])) for m in metrics]


def tune(algo: str, rep: str, X, y, metrics, n_trials: int, mode: str):
    """Retourne {métrique: (meilleurs_params, score_cv)} et le tableau des essais."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    best, frames = {}, []
    if mode == "multi":
        # Une étude multi-objectif : chaque essai est évalué sur les 4 métriques ;
        # on retient ensuite, pour chaque métrique, l'essai qui la maximise.
        study = optuna.create_study(directions=["maximize"] * len(metrics),
                                    sampler=optuna.samplers.TPESampler(seed=config.SEED))
        study.optimize(lambda t: _cv_scores(algo, t, rep, X, y, metrics), n_trials=n_trials)
        trials = [t for t in study.trials if t.values is not None]
        for i, m in enumerate(metrics):
            t = max(trials, key=lambda tr: (tr.values[i], np.mean(tr.values)))
            best[m] = (t.params, t.values[i])
        df = study.trials_dataframe()
        frames.append(df.rename(columns={f"values_{i}": f"cv_{m}" for i, m in enumerate(metrics)}))
    else:
        for m in metrics:
            study = optuna.create_study(direction="maximize",
                                        sampler=optuna.samplers.TPESampler(seed=config.SEED))
            study.optimize(lambda t: _cv_scores(algo, t, rep, X, y, [m])[0], n_trials=n_trials)
            best[m] = (study.best_params, study.best_value)
            frames.append(study.trials_dataframe().assign(metric=m))
    return best, pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------------
# 4. Boucle d'expériences + MLflow
# --------------------------------------------------------------------------------
def fit_and_evaluate(algo, rep, params, Xtr, ytr, Xte, yte):
    import optuna

    model = build(algo, optuna.trial.FixedTrial(params), rep)
    t0 = time.perf_counter()
    model.fit(Xtr, ytr)
    fit_time = time.perf_counter() - t0
    t1 = time.perf_counter()
    y_pred = model.predict(Xte)
    predict_time = time.perf_counter() - t1
    y_proba = model.predict_proba(Xte)[:, 1] if hasattr(model, "predict_proba") else None
    return model, evaluate(yte, y_pred, y_proba), fit_time, predict_time


def setup_mlflow():
    import mlflow

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    if mlflow.get_experiment_by_name(config.MLFLOW_EXPERIMENT) is None:
        mlflow.create_experiment(config.MLFLOW_EXPERIMENT, artifact_location=config.MLFLOW_ARTIFACTS)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)
    return mlflow


def _already_done(results_file, rep, algo, metrics) -> bool:
    """Vrai si (représentation, algorithme) est déjà dans results.csv avec ses modèles."""
    if not results_file.exists():
        return False
    df = pd.read_csv(results_file)
    done = df[(df["representation"] == rep) & (df["algorithm"] == algo)]
    return set(metrics) <= set(done["optimized_metric"]) and all(
        (config.MODELS_DIR / rep / f"{algo}__{m}.joblib").exists() for m in metrics)


def run_experiments(reps=None, algos=None, metrics=None, n_trials=None, mode=None, verbose=True,
                    resume=True):
    reps = reps or config.REPRESENTATIONS
    algos = algos or config.ALGORITHMS
    metrics = metrics or config.OPT_METRICS
    n_trials = n_trials or config.N_TRIALS
    mode = mode or config.OPTUNA_MODE

    data = prepare_data(verbose)
    feats = build_representations(data, reps, verbose)
    ytr, yte = data["train"]["y"].to_numpy(), data["test"]["y"].to_numpy()
    mlflow = setup_mlflow()

    results_file = config.ARTIFACTS_DIR / "results.csv"
    rows = []
    for rep in reps:
        F = feats[rep]
        for algo in algos:
            if resume and _already_done(results_file, rep, algo, metrics):
                if verbose:
                    print(f"=== {rep} / {algo} : déjà fait, ignoré (--no-resume pour refaire)", flush=True)
                continue
            if verbose:
                print(f"\n=== {rep} / {algo} : Optuna ({mode}, {n_trials} essais) ===", flush=True)
            t0 = time.perf_counter()
            best, trials_df = tune(algo, rep, F["X_train"], ytr, metrics, n_trials, mode)
            tune_time = time.perf_counter() - t0
            trials_path = config.ARTIFACTS_DIR / "optuna" / f"{rep}__{algo}.csv"
            trials_path.parent.mkdir(parents=True, exist_ok=True)
            trials_df.to_csv(trials_path, index=False)

            for m in metrics:
                params, cv_score = best[m]
                model, scores, fit_t, pred_t = fit_and_evaluate(
                    algo, rep, params, F["X_train"], ytr, F["X_test"], yte)
                model_path = config.MODELS_DIR / rep / f"{algo}__{m}.joblib"
                model_path.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(model, model_path, compress=3)

                row = {
                    "representation": rep, "algorithm": algo, "optimized_metric": m,
                    "n_features": F["n_features"], "cv_score": cv_score,
                    **{f"test_{k}": v for k, v in scores.items()},
                    "extraction_time_s": F["extraction_time"], "tuning_time_s": tune_time,
                    "fit_time_s": fit_t, "predict_time_ms_per_sms": 1000 * pred_t / len(yte),
                    "model_size_mb": model_path.stat().st_size / 1e6,
                    "params": json.dumps(params),
                    "model_path": model_path.relative_to(config.ROOT).as_posix(),
                }
                rows.append(row)
                with mlflow.start_run(run_name=f"{rep}-{algo}-{m}"):
                    mlflow.set_tags({"representation": rep, "algorithm": algo,
                                     "optimized_metric": m, "optuna_mode": mode,
                                     "model_path": row["model_path"]})
                    mlflow.log_params({**params, "n_trials": n_trials, "cv_folds": config.CV_FOLDS,
                                       "n_features": F["n_features"]})
                    mlflow.log_metrics({
                        f"cv_{m}": cv_score,
                        **{f"test_{k}": float(v) for k, v in scores.items()},
                        "extraction_time_s": F["extraction_time"], "tuning_time_s": tune_time,
                        "fit_time_s": fit_t, "predict_time_ms_per_sms": row["predict_time_ms_per_sms"],
                    })
                    mlflow.log_artifact(str(trials_path), artifact_path="optuna")
                if verbose:
                    print(f"  {METRIC_LABELS[m]:>6} -> test F1={scores['f1']:.3f} "
                          f"P={scores['precision']:.3f} R={scores['recall']:.3f} (CV {cv_score:.3f})")
            # sauvegarde au fur et à mesure (on peut interrompre et garder les résultats)
            _merge_results(results_file, rows)
    return _merge_results(results_file, rows)


def _merge_results(path, rows) -> pd.DataFrame:
    new = pd.DataFrame(rows)
    if path.exists() and len(new):
        old = pd.read_csv(path)
        key = ["representation", "algorithm", "optimized_metric"]
        old = old.merge(new[key], on=key, how="left", indicator=True)
        old = old[old["_merge"] == "left_only"].drop(columns="_merge")
        new = pd.concat([old, new], ignore_index=True)
    if len(new):
        new.to_csv(path, index=False)
    return new


def main():
    p = argparse.ArgumentParser(description="Entraînement UA3 détection de spam")
    p.add_argument("--reps", nargs="+", choices=["tfidf", "bert", "latent"])
    p.add_argument("--algos", nargs="+")
    p.add_argument("--metrics", nargs="+", choices=list(METRIC_LABELS))
    p.add_argument("--n-trials", type=int)
    p.add_argument("--mode", choices=["multi", "separate"])
    p.add_argument("--no-resume", action="store_true", help="refaire aussi les modèles déjà entraînés")
    a = p.parse_args()
    t0 = time.perf_counter()
    run_experiments(a.reps, a.algos, a.metrics, a.n_trials, a.mode, resume=not a.no_resume)
    res = pd.read_csv(config.ARTIFACTS_DIR / "results.csv")
    print(f"\nTerminé en {(time.perf_counter() - t0) / 60:.1f} min. "
          f"Résultats : {config.ARTIFACTS_DIR / 'results.csv'}")
    cols = ["representation", "algorithm", "optimized_metric", "test_f1", "test_precision", "test_recall"]
    print(res[cols].sort_values("test_f1", ascending=False).head(15).to_string(index=False))


if __name__ == "__main__":
    main()
