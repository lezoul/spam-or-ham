"""Interface Streamlit : tester la détection de spam sur des SMS écrits à la main.

Lancement :  streamlit run app.py
Pré-requis :  python -m src.train  (crée artifacts/results.csv et models/)
"""
import json

import altair as alt
import pandas as pd
import streamlit as st

import src  # noqa: F401  (fixe KERAS_BACKEND avant tout import de Keras)
from src import config
from src.inference import SpamPredictor, available_representations, has_results
from src.metrics import METRIC_LABELS
from src.models import ALGO_LABELS, REP_LABELS
from src.preprocessing import preprocess_steps

st.set_page_config(page_title="Spam or Ham ?", page_icon="📱", layout="wide")

EXAMPLES = {
    "Spam : gain": "WINNER!! You have been selected to receive a £900 prize reward! "
                   "To claim call 09061701461. Claim code KL341. Valid 12 hours only.",
    "Spam : abonnement": "FREE entry in 2 a wkly comp to win FA Cup final tkts. "
                         "Text FA to 87121 to receive entry question. T&C's apply 18+",
    "Ham : rendez-vous": "Hey, are we still meeting for lunch tomorrow at 12? Let me know.",
    "Ham : famille": "Ok mom, I'll call you when I get home. Don't forget to buy milk.",
}


@st.cache_resource(show_spinner="Chargement des modèles…")
def get_predictor():
    return SpamPredictor()


if not has_results():
    st.error("Aucun modèle entraîné. Lancez d'abord :  `python -m src.train`")
    st.stop()

predictor = get_predictor()
results = predictor.results            # tous les résultats (pour les comparaisons)
usable = predictor.usable_results()    # seulement les modèles présents ici (pour les prédictions)
reps_ok = [r for r in REP_LABELS if r in usable["representation"].unique()]
if not reps_ok:
    st.error("Aucun modèle utilisable trouvé dans `models/`. Lancez d'abord :  `python -m src.train`")
    st.stop()


def best_model(metric: str):
    """(représentation, algorithme) qui a le meilleur score test sur la métrique choisie."""
    df = usable[usable["optimized_metric"] == metric]
    row = df.loc[df[f"test_{metric}"].idxmax()]
    return row["representation"], row["algorithm"]


def set_optimal():
    """Bouton « modèle optimal » : F0.5, meilleur modèle disponible, seuil 0,5."""
    m = "f0_5" if "f0_5" in config.OPT_METRICS else config.OPT_METRICS[0]
    r, a = best_model(m)
    st.session_state.update(metric=m, mode="Choix manuel", rep=r, algo=a, threshold=0.50)


# --- Barre latérale -------------------------------------------------------------------
st.sidebar.title("⚙️ Paramètres")
st.sidebar.button("⭐ Régler sur le modèle optimal", on_click=set_optimal, type="primary", width="stretch",
                  help="Choisit F0.5 (précision d'abord), le modèle qui a le meilleur F0.5 sur le jeu de test, "
                       "et remet le seuil à 0,5.")
st.session_state.setdefault("metric", "f0_5" if "f0_5" in config.OPT_METRICS else config.OPT_METRICS[0])
metric = st.sidebar.selectbox(
    "Métrique optimisée par Optuna", config.OPT_METRICS, key="metric", format_func=lambda m: METRIC_LABELS[m],
    help="F0.5 privilégie la précision (ne pas bloquer un vrai message), "
         "F2 et le rappel privilégient la détection de tous les spams.")
mode = st.sidebar.radio("Modèles", ["Meilleur modèle par représentation", "Choix manuel"], key="mode")
if mode == "Choix manuel":
    if st.session_state.get("rep") not in reps_ok:
        st.session_state.pop("rep", None)
    rep = st.sidebar.selectbox("Représentation", reps_ok, key="rep", format_func=REP_LABELS.get)
    algos = sorted(usable.query("representation == @rep and optimized_metric == @metric")["algorithm"])
    if st.session_state.get("algo") not in algos:
        st.session_state.pop("algo", None)
    algo = st.sidebar.selectbox("Algorithme", algos, key="algo", format_func=ALGO_LABELS.get)
    chosen = [(rep, algo)]
else:
    best = predictor.best_per_representation(metric)
    chosen = [(r, a) for r, a in zip(best["representation"], best["algorithm"]) if r in reps_ok]
st.session_state.setdefault("threshold", 0.50)
threshold = st.sidebar.slider("Seuil de décision (probabilité de spam)", 0.05, 0.95, step=0.05, key="threshold")
r_best, a_best = best_model(metric)
row_best = usable.query("representation == @r_best and algorithm == @a_best and optimized_metric == @metric").iloc[0]
st.sidebar.info(f"**Optimal pour {METRIC_LABELS[metric]} :** {REP_LABELS[r_best]} + {ALGO_LABELS[a_best]}  \n"
                f"{METRIC_LABELS[metric]} test = {row_best[f'test_{metric}']:.3f} · "
                f"précision {row_best['test_precision']:.3f} · rappel {row_best['test_recall']:.3f}")
if reps_ok == ["tfidf"]:
    st.sidebar.caption("Version en ligne : seuls les modèles TF-IDF sont déployés. BERT et l'autoencodeur "
                       "demandent PyTorch (~2 Go) : ils fonctionnent en local.")
else:
    st.sidebar.caption("Les représentations BERT et latente chargent BERT (~440 Mo) au premier appel.")

st.title("📱 Spam or Ham ?")
st.caption("UA3 : détection de SMS indésirables avec TF-IDF, BERT et un autoencodeur")

tab_test, tab_compare, tab_ae, tab_about = st.tabs(
    ["🔎 Tester un SMS", "📊 Comparaison des modèles", "🧠 Autoencodeur", "ℹ️ À propos"])

# --- Onglet 1 : test ---------------------------------------------------------------------------
with tab_test:
    cols = st.columns(len(EXAMPLES))
    for col, (name, txt) in zip(cols, EXAMPLES.items()):
        if col.button(name, width="stretch"):
            st.session_state["sms"] = txt
    text = st.text_area("Écrivez un SMS (en anglais)", key="sms", height=110,
                        placeholder="Congratulations! You won a free iPhone, click here…")

    if st.button("Analyser", type="primary", disabled=not text.strip()):
        res_cols = st.columns(len(chosen))
        for col, (rep, algo) in zip(res_cols, chosen):
            with col, st.spinner(f"{REP_LABELS[rep]}…"):
                out = predictor.predict(text, rep, algo, metric)
                is_spam = out["proba_spam"] >= threshold
                row = usable.query("representation == @rep and algorithm == @algo "
                                    "and optimized_metric == @metric").iloc[0]
                st.markdown(f"**{REP_LABELS[rep]}** · {ALGO_LABELS[algo]}")
                if is_spam:
                    st.error(f"🚫 SPAM ({out['proba_spam']:.1%})")
                else:
                    st.success(f"✅ HAM ({1 - out['proba_spam']:.1%})")
                st.progress(out["proba_spam"], text=f"Probabilité de spam : {out['proba_spam']:.3f}")
                st.caption(f"{int(row['n_features'])} caractéristiques · "
                           f"{METRIC_LABELS[metric]} test = {row[f'test_{metric}']:.3f} · "
                           f"{out['time_ms']:.0f} ms")

        with st.expander("Voir les étapes du prétraitement (TF-IDF)"):
            steps = preprocess_steps(text)
            st.markdown(f"**1. Nettoyage :** `{steps['nettoye']}`")
            st.markdown(f"**2. Tokens :** {steps['tokens']}")
            st.markdown(f"**3. Sans mots vides :** {steps['sans_mots_vides']}")
            st.markdown(f"**4. Lemmes :** {steps['lemmes']}")
            st.caption("BERT reçoit le texte presque brut : son tokenizer WordPiece a besoin du contexte.")

# --- Onglet 2 : comparaison ---------------------------------------------------------------------
with tab_compare:
    df = results.query("optimized_metric == @metric").copy()
    df["Représentation"] = df["representation"].map(REP_LABELS)
    df["Algorithme"] = df["algorithm"].map(ALGO_LABELS)
    score_col = st.selectbox("Score affiché (jeu de test)",
                             ["f1", "f0_5", "f2", "recall", "precision", "pr_auc", "roc_auc"],
                             format_func=lambda c: METRIC_LABELS.get(c, c.upper().replace("_", "-")))
    chart = alt.Chart(df).mark_bar().encode(
        x=alt.X(f"test_{score_col}:Q", title=score_col, scale=alt.Scale(zero=False)),
        y=alt.Y("Algorithme:N", sort="-x"), color="Représentation:N", yOffset="Représentation:N",
        tooltip=["Représentation", "Algorithme", alt.Tooltip(f"test_{score_col}:Q", format=".3f")],
    ).properties(height=420)
    st.altair_chart(chart, width="stretch")

    st.subheader("Synthèse par représentation (meilleur algorithme)")
    best = predictor.best_per_representation(metric, usable_only=False)
    summary = pd.DataFrame({
        "Représentation": best["representation"].map(REP_LABELS),
        "Algorithme": best["algorithm"].map(ALGO_LABELS),
        "Nb caractéristiques": best["n_features"].astype(int),
        "Précision": best["test_precision"], "Rappel": best["test_recall"],
        "F1": best["test_f1"], "F0.5": best["test_f0_5"], "F2": best["test_f2"],
        "Extraction (s)": best["extraction_time_s"], "Entraînement (s)": best["fit_time_s"],
        "Prédiction (ms/SMS)": best["predict_time_ms_per_sms"],
    })
    st.dataframe(summary.style.format(precision=3), width="stretch", hide_index=True)

    with st.expander("Tous les résultats"):
        st.dataframe(results, width="stretch")
    st.caption("Détail de chaque essai Optuna : `mlflow ui --backend-store-uri sqlite:///mlflow.db`")

# --- Onglet 3 : autoencodeur ---------------------------------------------------------------------
with tab_ae:
    hist_f = config.ARTIFACTS_DIR / "ae_history.json"
    met_f = config.ARTIFACTS_DIR / "ae_metrics.json"
    if hist_f.exists():
        h = json.loads(hist_f.read_text())
        hdf = pd.DataFrame({"Époque": range(1, len(h["loss"]) + 1),
                            "Entraînement": h["loss"], "Validation": h["val_loss"]})
        st.line_chart(hdf, x="Époque", y=["Entraînement", "Validation"],
                      y_label="MSE (reconstruction)")
    if met_f.exists():
        m = json.loads(met_f.read_text())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("MSE test", f"{m['mse_test']:.3f}")
        c2.metric("Variance reconstruite (R²)", f"{m['r2_test']:.1%}")
        c3.metric("Cosinus moyen", f"{m['cosinus_moyen_test']:.3f}")
        c4.metric("Époques", m["epochs_run"])
        st.caption(f"768 → {' → '.join(map(str, config.AE_HIDDEN))} → {config.AE_LATENT_DIM} → "
                   f"{' → '.join(map(str, reversed(config.AE_HIDDEN)))} → 768")

# --- Onglet 4 : à propos ---------------------------------------------------------------------------
with tab_about:
    st.markdown("""
**Jeu de données :** SMS Spam Collection (UCI), 5 574 SMS en anglais (ham / spam).

**Trois représentations comparées :**
1. **TF-IDF** : nettoyage, tokenisation, mots vides, lemmatisation, puis unigrammes et bigrammes.
2. **BERT** (`bert-base-uncased`) : moyenne des embeddings contextuels, 768 dimensions.
3. **Autoencodeur** : compression des vecteurs BERT dans un espace latent de 32 dimensions.

**Classification :** 8 algorithmes, hyperparamètres optimisés avec **Optuna** pour F1, F2,
F0.5 et rappel, et toutes les expériences enregistrées dans **MLflow**.
""")
