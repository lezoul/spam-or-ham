"""Partie 2 : prétraitement textuel (nettoyage, tokenisation, normalisation linguistique).

Démarche du cours (Cours 10 / TP1) adaptée à des SMS en anglais :
1. Nettoyage et normalisation (regex) avec remplacement des « mots spéciaux »
2. Tokenisation par mot (NLTK, wordpunct_tokenize)
3. Suppression des mots vides (liste anglaise de NLTK, sauf les négations ;
   les contractions « don't », « can't », « dont »... sont développées en
   « do not », « can not » au nettoyage pour que « not » soit conservé)
4. Lemmatisation WordNet guidée par l'étiquette grammaticale (POS)
   (la racinisation Porter est disponible pour comparaison)
"""
from __future__ import annotations

import html
import re
from functools import lru_cache

import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import wordpunct_tokenize

# omw-1.4 (WordNet multilingue) n'est pas nécessaire pour l'anglais.
NLTK_PACKAGES = {
    "corpora/stopwords": "stopwords",
    "corpora/wordnet": "wordnet",
    "taggers/averaged_perceptron_tagger_eng": "averaged_perceptron_tagger_eng",
}
_NLTK_READY = False


def _nltk_has(path: str) -> bool:
    for candidate in (path, path + ".zip"):
        try:
            nltk.data.find(candidate)
            return True
        except LookupError:
            pass
    return False


def download_nltk_resources() -> None:
    """Vérifie / télécharge les ressources NLTK une seule fois par processus
    (nltk.data.find accède au disque : l'appeler à chaque SMS est très lent sous Windows)."""
    global _NLTK_READY
    if _NLTK_READY:
        return
    _NLTK_READY = True          # une seule tentative, même en cas d'échec
    missing = [pkg for path, pkg in NLTK_PACKAGES.items() if not _nltk_has(path)]
    for pkg in missing:
        nltk.download(pkg, quiet=True)
    still = [pkg for path, pkg in NLTK_PACKAGES.items() if not _nltk_has(path)]
    if still:
        raise RuntimeError("Ressources NLTK manquantes : " + ", ".join(still) +
                           ". Lancez : python -m nltk.downloader " + " ".join(still))


# --- 1. Nettoyage ----------------------------------------------------------------
# Les mots spéciaux sont des indices forts de spam : on garde l'information
# (« il y a un numéro ») sans garder la valeur exacte (qui ne se répète jamais).
# Émoticônes : signal d'émotion fréquent dans les SMS personnels (ham). Sans ce
# traitement, la suppression de la ponctuation les effacerait (« :) » -> « »).
_EYES = r"[:;=8xX]"
_NOSE = r"[-'^o]?"
RE_EMO_POS = re.compile(
    rf"(?<![\w:;=]){_EYES}{_NOSE}[)\]}}dDpP3*]+(?![\w])|(?<!\w)\(+{_NOSE}[:;=](?!\w)|<3+|\^_*\^")
RE_EMO_NEG = re.compile(
    rf"(?<![\w:;=])[:;=]'?{_NOSE}[(\[{{/\\|]+(?![\w])|(?<!\w)[)]+{_NOSE}[:;=](?!\w)|</3")

# Négations : « don't » deviendrait « don t » après la suppression de la ponctuation,
# et NLTK classe « don » et « t » comme mots vides -> la négation disparaîtrait.
# On développe donc les contractions négatives AVANT le nettoyage, pour garder « not ».
RE_NEG_IRREG = [(re.compile(r"\bcan['’]?t\b", re.I), "can not"),
                (re.compile(r"\bwon['’]?t\b", re.I), "will not"),
                (re.compile(r"\bshan['’]?t\b", re.I), "shall not"),
                (re.compile(r"\bain['’]?t\b", re.I), "is not")]
RE_NEG_NT = re.compile(r"n['’]t\b", re.I)              # don't, isn't, didn't... -> do not
# formes SMS sans apostrophe (liste explicite pour ne pas toucher « want », « event »...)
RE_NEG_SMS = re.compile(
    r"\b(do|does|did|is|are|was|were|has|have|had|could|would|should|must|need)nt\b", re.I)


def expand_negations(text: str) -> str:
    for rx, repl in RE_NEG_IRREG:
        text = rx.sub(repl, text)
    text = RE_NEG_NT.sub(" not", text)
    return RE_NEG_SMS.sub(r"\1 not", text)


RE_URL = re.compile(r"(https?://\S+|www\.\S+|\b\S+\.(com|co\.uk|net|org|biz)\S*)")
RE_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
RE_MONEY = re.compile(r"[£$€]\s?\d+([.,]\d+)?|\d+([.,]\d+)?\s?(p|pence|gbp)\b")
RE_PHONE = re.compile(r"\b\+?\d[\d\s-]{8,}\d\b|\b\d{5,}\b")
RE_NUMBER = re.compile(r"\d+")
RE_NON_WORD = re.compile(r"[^\w\s]")
RE_SPACES = re.compile(r"\s+")

SPECIAL_TOKENS = {"url", "email", "money", "phonenumber", "number", "emopos", "emoneg"}

# Change ce numéro quand le nettoyage change : le cache du prétraitement est alors recalculé.
PREPROCESSING_VERSION = 3


def clean_text(text: str) -> str:
    """Nettoie et normalise un SMS brut."""
    text = html.unescape(text)          # &lt; &gt; &amp; -> < > &
    text = RE_EMO_NEG.sub(" emoneg ", text)   # avant les chiffres (« <3 ») et la ponctuation
    text = RE_EMO_POS.sub(" emopos ", text)
    text = expand_negations(text)      # don't -> do not (avant la ponctuation)
    text = text.lower()                 # mise en minuscules
    text = RE_URL.sub(" url ", text)
    text = RE_EMAIL.sub(" email ", text)
    text = RE_MONEY.sub(" money ", text)
    text = RE_PHONE.sub(" phonenumber ", text)
    text = RE_NUMBER.sub(" number ", text)
    text = RE_NON_WORD.sub(" ", text)   # ponctuation et caractères spéciaux
    text = text.replace("_", " ")
    return RE_SPACES.sub(" ", text).strip()


# --- 2. Tokenisation ---------------------------------------------------------------
def tokenize(text: str) -> list[str]:
    return wordpunct_tokenize(text)


# --- 3. Mots vides -------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_stopwords() -> frozenset[str]:
    download_nltk_resources()
    # On garde les négations : « not » / « no » changent le sens d'un message.
    return frozenset(stopwords.words("english")) - {"not", "no", "nor"}


def remove_stopwords(tokens: list[str]) -> list[str]:
    sw = get_stopwords()
    return [t for t in tokens if t not in sw]


# --- 4. Normalisation linguistique ---------------------------------------------------
_lemmatizer = WordNetLemmatizer()
_stemmer = PorterStemmer()


def _wordnet_pos(tag: str) -> str:
    return {"J": wordnet.ADJ, "V": wordnet.VERB, "R": wordnet.ADV}.get(tag[:1], wordnet.NOUN)


def lemmatize(tokens: list[str]) -> list[str]:
    download_nltk_resources()
    if not tokens:
        return []
    tagged = nltk.pos_tag(tokens)
    return [
        t if t in SPECIAL_TOKENS else _lemmatizer.lemmatize(t, _wordnet_pos(tag))
        for t, tag in tagged
    ]


def stem(tokens: list[str]) -> list[str]:
    return [t if t in SPECIAL_TOKENS else _stemmer.stem(t) for t in tokens]


# --- Pipeline complet ------------------------------------------------------------------
def preprocess(text: str, method: str = "lemma") -> str:
    """Texte brut -> texte prétraité (tokens séparés par des espaces) pour TF-IDF."""
    tokens = remove_stopwords(tokenize(clean_text(text)))
    tokens = lemmatize(tokens) if method == "lemma" else stem(tokens) if method == "stem" else tokens
    return " ".join(tokens)


def preprocess_steps(text: str) -> dict:
    """Détail de chaque étape (utilisé dans le notebook et l'interface Streamlit)."""
    cleaned = clean_text(text)
    tokens = tokenize(cleaned)
    no_sw = remove_stopwords(tokens)
    return {
        "brut": text,
        "nettoye": cleaned,
        "tokens": tokens,
        "sans_mots_vides": no_sw,
        "lemmes": lemmatize(no_sw),
        "racines": stem(no_sw),
    }


def preprocess_corpus(texts, method: str = "lemma") -> list[str]:
    download_nltk_resources()
    return [preprocess(t, method) for t in texts]


def bert_light_clean(text: str) -> str:
    """Prétraitement spécifique à BERT : nettoyage léger uniquement.
    BERT a besoin de la phrase naturelle (ordre, mots vides, ponctuation) pour
    construire le contexte ; son tokenizer WordPiece gère la casse et les
    sous-mots. On décode seulement les entités HTML et on normalise les espaces."""
    return RE_SPACES.sub(" ", html.unescape(text)).strip()
