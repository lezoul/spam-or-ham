# 📱 Spam or Ham : détection de SMS indésirables

[![Ouvrir dans Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://spam-or-no.streamlit.app/)

> 🌐 **Démo en ligne :** [spam-or-no.streamlit.app](https://spam-or-no.streamlit.app/) (version TF-IDF)

Projet UA3 du cours **IFM30513 : IA appliquée au prétraitement des données**.

On compare trois représentations numériques de SMS pour détecter les spams :

| Représentation | Méthode | Dimension |
|---|---|---|
| **TF-IDF** | nettoyage, tokenisation, mots vides, lemmatisation, unigrammes et bigrammes | 6 156 (creuse) |
| **BERT** | `bert-base-uncased` gelé, moyenne des embeddings contextuels | 768 (dense) |
| **Latent** | autoencodeur 768 → 384 → 128 → **32** → 128 → 384 → 768 entraîné sur BERT | 32 (dense) |

Pour chaque représentation, **8 algorithmes** sont entraînés (régression logistique, SVM linéaire, Naive Bayes, KNN,
arbre de décision, forêt aléatoire, XGBoost, MLP). Leurs hyperparamètres sont optimisés avec **Optuna** pour **F1, F2,
F0.5 et rappel**, et toutes les expériences sont suivies dans **MLflow**. Une interface **Streamlit** permet de tester
des SMS écrits à la main.

Jeu de données : [SMS Spam Collection (UCI)](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), téléchargé automatiquement.

---

## 📁 Structure

```
├── config.yaml              # tous les paramètres (chemins, seed, Optuna, BERT, autoencodeur, MLflow)
├── requirements.txt         # versions épinglées (reproductibilité)
├── app.py                   # interface Streamlit
├── deploy/                  # version en ligne : streamlit_app.py + requirements.txt légers
├── src/
│   ├── config.py            # lecture de config.yaml
│   ├── data.py              # partie 1 : chargement, qualité, découpage stratifié
│   ├── preprocessing.py     # partie 2 : nettoyage, tokenisation, mots vides, lemmatisation
│   ├── features.py          # parties 3-4 : TF-IDF et embeddings BERT
│   ├── autoencoder.py       # partie 5 : autoencodeur Keras
│   ├── models.py            # partie 6 : 8 algorithmes et espaces de recherche Optuna
│   ├── metrics.py           # précision, rappel, F1, F0.5, F2, ROC-AUC, PR-AUC
│   ├── train.py             # pipeline complet : Optuna, MLflow, sauvegarde des modèles
│   └── inference.py         # prédiction sur un nouveau SMS (utilisé par Streamlit)
├── notebooks/
│   └── UA3_detection_spam.ipynb   # exécution et analyse (parties 1 à 7)
├── docs/                    # Resume_cours.pdf et UA3_Presentation.pptx
├── artifacts/               # (généré) résultats, figures, caches
└── models/                  # (généré) modèles entraînés
```

---

## ⚙️ Installation (Windows, PowerShell)

Il faut **Python 3.11 ou plus récent** (testé avec Python 3.14). Pour vérifier la version : `python --version`.

```powershell
cd "C:\Users\Admin\Desktop\Cours S1\S3\IA pour prétraitement\Spam or not"

# 1. Créer et activer un environnement virtuel
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# Si PowerShell bloque le script :  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

# 2. Installer les bibliothèques (environ 5 à 10 min, ~2 Go avec PyTorch)
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Télécharger les ressources NLTK (une seule fois)
python -m nltk.downloader stopwords wordnet averaged_perceptron_tagger_eng
```

Le modèle **BERT** (`bert-base-uncased`, ~440 Mo) se télécharge **automatiquement** au premier lancement, puis il reste
en cache dans `%USERPROFILE%\.cache\huggingface`.

> macOS / Linux : `python3 -m venv .venv && source .venv/bin/activate`, puis les mêmes commandes.

---

## 🚀 Utilisation

### Option A : notebook (livrable)
```powershell
jupyter notebook notebooks/UA3_detection_spam.ipynb
```
Exécutez toutes les cellules (*Run All*). La partie 6 lance l'entraînement complet si aucun résultat n'existe encore.

### Option B : scripts
```powershell
python -u -m src.train --n-trials 6                  # ce qui a été utilisé pour les résultats ci-dessous
python -m src.train --reps tfidf --no-resume         # refaire une seule représentation
python -m src.train --reps tfidf --algos logreg xgboost --metrics f0_5
python -m src.train --reps tfidf --algos logreg xgboost --metrics f0_5
```

### Interface Streamlit
```powershell
streamlit run app.py
```
- **Tester un SMS** : prédiction (spam ou ham, avec la probabilité) pour chaque représentation, choix de la métrique optimisée
  (F1, F2, F0.5, rappel) et de l'algorithme, seuil de décision réglable, étapes du prétraitement affichées.
- **Comparaison des modèles** : graphiques et tableau de synthèse.
- **Autoencodeur** : courbes d'apprentissage et qualité de reconstruction.
- Bouton **⭐ Régler sur le modèle optimal** : F0.5, meilleur modèle disponible, seuil 0,5.

### Version en ligne (Streamlit Community Cloud)
👉 **https://spam-or-no.streamlit.app/**

La version en ligne utilise seulement les **modèles TF-IDF** (le meilleur modèle du projet), car BERT demande PyTorch (~2 Go).
- point d'entrée : `deploy/streamlit_app.py` ;
- dépendances légères : `deploy/requirements.txt` (sans PyTorch, Keras, MLflow ni Optuna) ;
- modèles publiés : `models/tfidf_vectorizer.joblib` et `models/tfidf/` (sauf le MLP, trop lourd).

### MLflow
```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```
Ouvrez ensuite http://127.0.0.1:5000, puis l'expérience **UA3-spam-detection** : chaque modèle y apparaît avec ses hyperparamètres, ses métriques CV et test, ses temps de calcul et l'historique Optuna.

---

## 🏆 Résultats

Jeu de test : 1 035 SMS (131 spams), après suppression de 403 doublons. Optuna : 6 essais par modèle, validation croisée stratifiée à 3 plis. Temps mesurés sur CPU, sans carte graphique.

| | TF-IDF | BERT | Latent (AE) |
|---|---|---|---|
| Nombre de caractéristiques | 6 156 (creuses à 99,8 %) | 768 | **32** |
| F0.5, régression logistique (même algorithme) | **0,973** | 0,920 | 0,953 |
| Faux positifs / spams manqués (rég. logistique) | 2 / 9 | 12 / 6 | 5 / 10 |
| F0.5, meilleur algorithme | **0,983** (SVM linéaire) | 0,979 (SVM linéaire) | 0,965 (XGBoost) |
| Extraction des caractéristiques | **≈ 40 s** (prétraitement compris) | ≈ 35 min | ≈ 79 min (BERT + AE) |

**À retenir :** TF-IDF + SVM linéaire donne le meilleur modèle (1 seul vrai SMS bloqué sur 1 035), pour environ 50 fois moins de calcul que BERT. L'autoencodeur réduit BERT de 768 à 32 dimensions (R² de reconstruction 0,59) et fait mieux que BERT brut avec la régression logistique.

---

## 🔧 Configuration

Tout se règle dans `config.yaml`, par exemple :
```yaml
training:
  optuna_mode: multi     # multi : 1 étude multi-objectif (4 métriques) | separate : 1 étude par métrique
  n_trials: 6
autoencoder:
  latent_dim: 32
```
Pour tester une autre configuration sans modifier le fichier : `$env:SPAM_CONFIG="mon_config.yaml"`.

---

## 📊 Choix de la métrique

La classe positive est **spam**.

| Métrique | Privilégie | Usage |
|---|---|---|
| F1 | l'équilibre précision / rappel | référence |
| **F0.5** | la **précision** : ne pas bloquer un vrai message | **recommandée pour un filtre anti-spam** |
| F2 | le **rappel** : attraper le plus de spams possible | sécurité / hameçonnage |
| Rappel | ne rater aucun spam | à éviter seul (on peut tout classer en spam) |

---

## 🔁 Reproductibilité
- versions épinglées dans `requirements.txt` ;
- graine unique (`seed: 42`) pour le découpage, Optuna, les modèles et Keras ;
- les doublons sont supprimés **avant** le découpage, et TF-IDF, scaler et autoencodeur sont **ajustés sur le train uniquement** ;
- caches : embeddings BERT (`artifacts/bert_*.npy`), autoencodeur (`models/autoencoder/`).
