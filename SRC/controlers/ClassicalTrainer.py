import os
import json
import copy
import time
from datetime import datetime
from threading import Thread
from typing import List, Dict, Union, Tuple

import numpy as np
import pandas as pd
import joblib
from gensim.models import Word2Vec, FastText
from gensim.models.doc2vec import Doc2Vec
from sklearn.svm import SVC
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from src.helpers.config import CLASSICAL_DEFAULT_PATH, CLASSICAL_ACTIVE_PATH, CLASSICAL_METHODS

SVM_PARAMS = {
    'bow':       {'kernel': 'linear', 'C': 1.0},
    'tfidf':     {'kernel': 'rbf', 'C': 0.98, 'gamma': 0.15},
    'skip_gram': {'kernel': 'rbf', 'C': 0.98, 'gamma': 0.15},
    'word2vec':  {'kernel': 'rbf', 'C': 0.98, 'gamma': 0.15},
    'dm':        {'kernel': 'rbf', 'C': 0.98, 'gamma': 0.15},
    'dbow':      {'kernel': 'rbf', 'C': 0.98, 'gamma': 0.15},
    'fasttext':  {'kernel': 'rbf', 'C': 0.98, 'gamma': 0.15},
}


def _avg_vector(tokens: List[str], model, vector_size: int) -> np.ndarray:
    vectors = [model.wv[w] for w in tokens if w in model.wv]
    if not vectors:
        return np.zeros(vector_size)
    return np.mean(vectors, axis=0)


class ClassicalTrainer:

    def __init__(self) -> None:
        self._processor = joblib.load(os.path.join(CLASSICAL_DEFAULT_PATH, 'processor.pkl'))

        # Fixed vectorizers / embeddings
        self._bow_vectorizer = joblib.load(os.path.join(CLASSICAL_DEFAULT_PATH, 'bow_vectorizer.pkl'))
        self._tfidf_vectorizer = joblib.load(os.path.join(CLASSICAL_DEFAULT_PATH, 'tfidf_vectorizer.pkl'))
        self._w2v_skip_gram = Word2Vec.load(os.path.join(CLASSICAL_DEFAULT_PATH, 'w2v_skip_gram.model'))
        self._w2v_cbow = Word2Vec.load(os.path.join(CLASSICAL_DEFAULT_PATH, 'w2v_cbow.model'))
        self._d2v_dm = Doc2Vec.load(os.path.join(CLASSICAL_DEFAULT_PATH, 'doc2vec_dm.model'))
        self._d2v_dbow = Doc2Vec.load(os.path.join(CLASSICAL_DEFAULT_PATH, 'doc2vec_dbow.model'))
        self._fasttext = FastText.load(os.path.join(CLASSICAL_DEFAULT_PATH, 'fasttext.model'))

        # Per-method state: status, method
        self._models: Dict[str, object] = {}
        self._statuses: Dict[str, Dict] = {}
        self._default_models: Dict[str, object] = {}
        self._default_statuses: Dict[str, Dict] = {}
        self._pipelines: Dict[str, object] = {}
        self._running_threads: Dict[str, Thread] = {}
        # Last inference time (in seconds) measured per model, updated on
        # every call to predict() or predict_one_method().
        self._last_inference_timings: Dict[str, float] = {}

        for method in CLASSICAL_METHODS:
            self._load_slot(method)

    # ---------- Loading ----------

    def _slot_paths(self, method: str):
        return {
            'default_model': os.path.join(CLASSICAL_DEFAULT_PATH, 'svm_models', f'svm_{method}.pkl'),
            'active_model': os.path.join(CLASSICAL_ACTIVE_PATH, f'svm_{method}_active.joblib'),
            'active_status': os.path.join(CLASSICAL_ACTIVE_PATH, f'status_{method}.json'),
        }

    def _load_slot(self, method: str) -> None:
        paths = self._slot_paths(method)

        default_model = joblib.load(paths['default_model']) if os.path.exists(paths['default_model']) else None
        default_status = {
            'status': 'Model Ready' if default_model is not None else 'No Model Found',
            'timestamp': datetime.now().isoformat(),
            'classes': default_model.classes_.tolist() if default_model is not None else [],
            'evaluation': {},
            'source': 'notebook_default',
        }
        self._default_models[method] = default_model
        self._default_statuses[method] = default_status

        if os.path.exists(paths['active_model']):
            self._models[method] = joblib.load(paths['active_model'])
            if os.path.exists(paths['active_status']):
                with open(paths['active_status']) as f:
                    self._statuses[method] = json.load(f)
            else:
                self._statuses[method] = copy.deepcopy(default_status)
        elif default_model is not None:
            # No on-the-fly model has been trained yet -> use the default
            self._models[method] = default_model
            self._statuses[method] = copy.deepcopy(default_status)
        else:
            self._models[method] = None
            self._statuses[method] = default_status

    # ---------- Feature extraction (fixed, not trained) ----------

    def _clean_and_tokenize(self, texts: List[str]) -> Tuple[pd.Series, List[List[str]]]:
        """
        Runs the (expensive) Arabic text cleaning + morphological lemmatization ONCE
        per request, instead of once per method. The result is reused across all
        7 classical methods.
        """
        clean_texts = self._processor.transform(pd.Series(texts))
        tokens_list = [t.split() for t in clean_texts]
        return clean_texts, tokens_list

    def _vectorize_from_clean(self, clean_texts: pd.Series, tokens_list: List[List[str]], method: str) -> np.ndarray:
        if method == 'bow':
            return self._bow_vectorizer.transform(clean_texts).toarray()
        if method == 'tfidf':
            return self._tfidf_vectorizer.transform(clean_texts).toarray()
        if method == 'skip_gram':
            return np.array([_avg_vector(t, self._w2v_skip_gram, self._w2v_skip_gram.vector_size) for t in tokens_list])
        if method == 'word2vec':
            return np.array([_avg_vector(t, self._w2v_cbow, self._w2v_cbow.vector_size) for t in tokens_list])
        if method == 'dm':
            return np.array([self._d2v_dm.infer_vector(t, epochs=self._d2v_dm.epochs) for t in tokens_list])
        if method == 'dbow':
            return np.array([self._d2v_dbow.infer_vector(t, epochs=self._d2v_dbow.epochs) for t in tokens_list])
        if method == 'fasttext':
            return np.array([_avg_vector(t, self._fasttext, self._fasttext.vector_size) for t in tokens_list])

        raise ValueError(f"Unknown method: {method}")

    def _vectorize(self, texts: List[str], method: str) -> np.ndarray:
        """
        Used by training (single method at a time) where there's no benefit to
        caching the cleaned text across methods.
        """
        clean_texts, tokens_list = self._clean_and_tokenize(texts)
        return self._vectorize_from_clean(clean_texts, tokens_list, method)

    # ---------- Status ----------

    def _update_status(self, method: str, status: str, classes: List = [], evaluation: Dict = {}) -> None:
        self._statuses[method] = {
            'status': status,
            'timestamp': datetime.now().isoformat(),
            'classes': classes,
            'evaluation': evaluation,
            'source': 'on_the_fly',
        }
        with open(self._slot_paths(method)['active_status'], 'w') as f:
            json.dump(self._statuses[method], f, indent=2, ensure_ascii=False)

    def get_status(self, method: str) -> Dict:
        return self._statuses.get(method, {'status': 'Unknown'})

    def get_all_statuses(self) -> Dict[str, Dict]:
        return {m: self.get_status(m) for m in CLASSICAL_METHODS}

    # ---------- Training (on-the-fly, SVM only) ----------

    def _train_job(self, method: str, X_train, y_train, X_test, y_test, started_at: float) -> None:
        try:
            params = SVM_PARAMS.get(method, {'kernel': 'rbf', 'C': 0.98, 'gamma': 0.15})
            svc = SVC(random_state=42, probability=True, **params)
            svc.fit(X_train, y_train)

            report = classification_report(y_test, svc.predict(X_test), output_dict=True, zero_division=0)
            report['duration_seconds'] = round(time.perf_counter() - started_at, 3)
            classes = svc.classes_.tolist()

            joblib.dump(svc, self._slot_paths(method)['active_model'], compress=9)
            self._models[method] = svc
            self._pipelines.pop(method, None)

            self._update_status(method, 'Model Ready', classes, report)
        except Exception as exc:
            duration = round(time.perf_counter() - started_at, 3)
            self._update_status(method, 'Training Failed', [], {'error': str(exc), 'duration_seconds': duration})
        finally:
            self._running_threads.pop(method, None)

    def train(self, method: str, texts: List[str], labels: List[Union[str, int]]) -> None:
        if method not in CLASSICAL_METHODS:
            raise ValueError(f"method must be one of: {CLASSICAL_METHODS}")

        if method in self._running_threads:
            raise Exception(f"Training is already running for model {method}")

        X = self._vectorize(texts, method)
        X_train, X_test, y_train, y_test = train_test_split(
            X, labels, test_size=0.2, random_state=42
        )

        self._update_status(method, 'Training')

        started_at = time.perf_counter()
        t = Thread(target=self._train_job, args=(method, X_train, y_train, X_test, y_test, started_at))
        self._running_threads[method] = t
        t.start()

    # ---------- Predict ----------

    def predict_one_method_from_clean(self, clean_texts: pd.Series, tokens_list: List[List[str]], method: str) -> List[Dict]:
        model = self._models.get(method)
        if model is None:
            return [{'error': 'No Trained Model Was Found.'} for _ in range(len(tokens_list))]

        X = self._vectorize_from_clean(clean_texts, tokens_list, method)
        classes = model.classes_.tolist()

        try:
            probs = model.predict_proba(X)
        except AttributeError:
            if hasattr(model, 'decision_function'):
                scores = model.decision_function(X)
                if scores.ndim == 1:
                    p1 = 1.0 / (1.0 + np.exp(-np.clip(scores, -500, 500)))
                    probs = np.column_stack([1.0 - p1, p1])
                else:
                    exp_s = np.exp(scores - np.max(scores, axis=1, keepdims=True))
                    probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
            else:
                preds = model.predict(X)
                probs = np.array([[1.0 if c == p else 0.0 for c in classes] for p in preds])

        return [
            {cls: round(float(p), 3) for cls, p in zip(classes, row)}
            for row in probs
        ]

    def predict_one_method(self, texts: List[str], method: str) -> List[Dict]:
        clean_texts, tokens_list = self._clean_and_tokenize(texts)
        t0 = time.perf_counter()
        result = self.predict_one_method_from_clean(clean_texts, tokens_list, method)
        self._last_inference_timings = {method: round(time.perf_counter() - t0, 4)}
        return result

    def predict(self, texts: List[str]) -> Dict[str, List[Dict]]:
        # Clean + lemmatize ONCE for all 7 classical methods, instead of once per method.
        clean_texts, tokens_list = self._clean_and_tokenize(texts)
        results = {}
        timings = {}
        for method in CLASSICAL_METHODS:
            t0 = time.perf_counter()
            results[method] = self.predict_one_method_from_clean(clean_texts, tokens_list, method)
            timings[method] = round(time.perf_counter() - t0, 4)
        self._last_inference_timings = timings
        return results

    def get_last_inference_timings(self) -> Dict[str, float]:
        """Elapsed time (in seconds) of the last predict()/predict_one_method() call, per model."""
        return dict(self._last_inference_timings)

    # ---------- Reset to default ----------

    def use_default_model(self, method: str) -> None:
        default_model = self._default_models.get(method)
        if default_model is None:
            raise Exception(f"No default model found for {method}")

        self._models[method] = default_model
        self._statuses[method] = copy.deepcopy(self._default_statuses[method])

        joblib.dump(self._models[method], self._slot_paths(method)['active_model'], compress=9)
        with open(self._slot_paths(method)['active_status'], 'w') as f:
            json.dump(self._statuses[method], f, indent=2, ensure_ascii=False)