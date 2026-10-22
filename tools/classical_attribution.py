"""Classical text/style attribution component, extracted from the CPU notebook.

Fit on each training fold separately. The fixed weights reproduce the previous
selected architecture; this module never loads the all-data fitted artifact.
Decision scores are centered/scaled margins, not calibrated probabilities.
"""

import re
import string
from collections import Counter

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC
from sklearn.utils.validation import check_is_fitted

FUNCTION_WORDS = tuple(sorted(ENGLISH_STOP_WORDS))
PUNCTUATION = string.punctuation + "—–“”‘’…\n\t"
CLASSICAL_WEIGHTS = {"nb_svm": 0.25, "text_svm": 0.25, "style": 0.50}


def style_features(texts):
    rows = []
    for text in texts:
        words = re.findall(r"\b\w+\b", text)
        n_words, n_chars = max(1, len(words)), max(1, len(text))
        lower_words = [word.lower() for word in words]
        counts = Counter(lower_words)
        word_lengths = np.array([len(word) for word in words] or [0])
        sentences = [part for part in re.split(r"[.!?]+\s+", text) if part.strip()]
        sentence_lengths = [len(re.findall(r"\b\w+\b", part)) for part in sentences] or [0]
        row = [
            np.log1p(n_words), np.log1p(n_chars), len(sentences),
            word_lengths.mean(), word_lengths.std(),
            np.mean(sentence_lengths), np.std(sentence_lengths),
            len(counts) / n_words,
            sum(word[0].isupper() for word in words) / n_words,
            sum(word.isupper() for word in words) / n_words,
            sum(char.isdigit() for char in text) / n_chars,
            sum(char.isspace() for char in text) / n_chars,
            text.count("\n"), text.count("\n\n"), text.count("  "),
        ]
        row.extend(text.count(mark) / n_words for mark in PUNCTUATION)
        row.extend(np.count_nonzero(word_lengths == length) / n_words for length in range(1, 16))
        row.extend(counts.get(word, 0) / n_words for word in FUNCTION_WORDS)
        letters = Counter(char.lower() for char in text if char.isalpha())
        row.extend(letters.get(char, 0) / n_chars for char in string.ascii_lowercase)
        rows.append(row)
    return np.asarray(rows, dtype=np.float32)

def make_text_features(enriched):
    word_options = dict(ngram_range=(1, 2), min_df=2, max_features=80000, sublinear_tf=True)
    char_options = dict(analyzer="char", min_df=3, lowercase=False, sublinear_tf=True)
    if enriched:
        word_options.update(token_pattern=r"(?u)\b\w+\b|[^\w\s]", lowercase=False, dtype=np.float32)
        char_options.update(ngram_range=(1, 5), max_features=150000, dtype=np.float32)
    else:
        char_options.update(ngram_range=(3, 5), max_features=120000)
    return FeatureUnion([
        ("word", TfidfVectorizer(**word_options)),
        ("char", TfidfVectorizer(**char_options)),
    ], n_jobs=1)

class NBSVMClassifier(ClassifierMixin, BaseEstimator):
    """One-vs-rest NB-SVM; el log-ratio se aprende solo durante fit."""
    def __init__(self, C=1.0, alpha=1.0, random_state=42):
        self.C = C
        self.alpha = alpha
        self.random_state = random_state

    def fit(self, X, y):
        X = X.tocsr()
        if self.alpha <= 0 or (X.data < 0).any():
            raise ValueError("NB-SVM requiere alpha > 0 y rasgos no negativos.")
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        coefficients, intercepts = [], []
        for label in self.classes_:
            positive = y == label
            p = np.asarray(X[positive].sum(axis=0)).ravel() + self.alpha
            q = np.asarray(X[~positive].sum(axis=0)).ravel() + self.alpha
            ratio = np.log((p / p.sum()) / (q / q.sum()))
            svm = LinearSVC(C=self.C, dual="auto", max_iter=5000, random_state=self.random_state)
            svm.fit(X.multiply(ratio).tocsr(), positive)
            # X*r @ w equivale a X @ (r*w): no hace falta guardar cada SVM.
            coefficients.append(svm.coef_.ravel() * ratio)
            intercepts.append(svm.intercept_[0])
        self.coef_ = np.vstack(coefficients)
        self.intercept_ = np.asarray(intercepts)
        return self

    def decision_function(self, X):
        check_is_fitted(self, "coef_")
        if X.shape[1] != self.n_features_in_:
            raise ValueError("El número de rasgos no coincide con el entrenamiento.")
        return np.asarray(X @ self.coef_.T) + self.intercept_

    def predict(self, X):
        return self.classes_[self.decision_function(X).argmax(axis=1)]

def fit_components(texts, labels, names, seed=42):
    """Comparte la vectorización enriquecida para evitar ajustes repetidos."""
    texts, labels = list(texts), np.asarray(list(labels))
    classes = np.unique(labels)
    names = set(names)
    models = {}
    if "baseline" in names:
        models["baseline"] = Pipeline([
            ("features", make_text_features(enriched=False)),
            ("classifier", LinearSVC(C=1.0, class_weight="balanced", dual="auto",
                                     random_state=seed, max_iter=5000)),
        ]).fit(texts, labels)
    if names & {"text_svm", "nb_svm"}:
        features = make_text_features(enriched=True)
        X = features.fit_transform(texts).tocsr()
        if "text_svm" in names:
            svm = LinearSVC(C=0.3, class_weight="balanced", dual="auto",
                            random_state=seed, max_iter=5000).fit(X, labels)
            models["text_svm"] = Pipeline([("features", features), ("classifier", svm)])
        if "nb_svm" in names:
            nb_svm = NBSVMClassifier(C=1.0, random_state=seed).fit(X, labels)
            models["nb_svm"] = Pipeline([("features", features), ("classifier", nb_svm)])
        del X
    if "style" in names:
        models["style"] = Pipeline([
            ("features", FunctionTransformer(style_features, validate=False)),
            ("classifier", HistGradientBoostingClassifier(
                max_iter=200, max_leaf_nodes=7, learning_rate=0.08,
                l2_regularization=3.0, early_stopping=False, random_state=seed,
            )),
        ]).fit(texts, labels)
    for model in models.values():
        assert np.array_equal(model.classes_, classes)
    return models

def component_scores(name, model, texts):
    if name == "style":
        return np.log(np.clip(model.predict_proba(texts), 1e-6, 1))
    return model.decision_function(texts)

def normalize_scores(scores):
    scores = np.asarray(scores)
    centered = scores - scores.mean(axis=1, keepdims=True)
    return centered / (scores.std(axis=1, keepdims=True) + 1e-6)

def blend_scores(scores, weights):
    return sum(weight * normalize_scores(scores[name]) for name, weight in weights.items())

class AttributionEnsemble:
    """Modelo de texto completo; guarda vocabularios, clasificadores y pesos."""
    def __init__(self, models, weights, classes):
        self.models = {name: models[name] for name in weights}
        self.weights = dict(weights)
        self.classes_ = np.asarray(classes)
        for model in self.models.values():
            if not np.array_equal(model.classes_, self.classes_):
                raise ValueError("Orden de clases incoherente entre componentes.")

    def decision_function(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        texts = list(texts)
        if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Proporciona uno o varios textos no vacíos.")
        scores = {name: component_scores(name, model, texts) for name, model in self.models.items()}
        return blend_scores(scores, self.weights)

    def predict(self, texts):
        return self.classes_[self.decision_function(texts).argmax(axis=1)]

def fit_classical(texts, labels, seed=42):
    """Fit the fixed 25% NB-SVM / 25% SVM / 50% style ensemble on these rows."""
    if isinstance(texts, str):
        raise ValueError("Training expects an iterable of documents, not one string.")
    texts, labels = list(texts), np.asarray(list(labels))
    if not texts or len(texts) != len(labels):
        raise ValueError("Training texts and labels must have the same positive length.")
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Every training text must be a non-empty string.")
    classes = np.unique(labels)
    if len(classes) < 3:
        raise ValueError("This multiclass ensemble requires at least three classes.")
    models = fit_components(texts, labels, CLASSICAL_WEIGHTS, seed=seed)
    return AttributionEnsemble(models, CLASSICAL_WEIGHTS, classes)

