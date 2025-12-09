import os
import joblib
import numpy as np
from typing import Tuple

ROOT = os.path.join(os.path.dirname(__file__), '..')
TFIDF_PATH = os.path.join(ROOT, 'models', 'tfidf.joblib')
LOGREG_PATH = os.path.join(ROOT, 'models', 'logreg_tfidf.joblib')

def load_models():
    tfidf = joblib.load(TFIDF_PATH)
    model = joblib.load(LOGREG_PATH)
    return tfidf, model

def map_class_to_label(pred):
    mapping = {0:'Not',1:'Moderate',2:'Highly'}
    return mapping.get(int(pred), 'Unknown')

def score_from_probas(probas):
    """
    Convert class probabilities to a 0-100 suitability score.

    probas may be a list or numpy array. We convert to numpy array,
    guard against zero-sum, and return a float score.
    """
    arr = np.asarray(probas, dtype=float)
    weights = np.array([0.0, 50.0, 100.0], dtype=float)
    total = arr.sum()
    if total == 0 or np.isnan(total):
        # fallback if something strange happened
        return 0.0
    return float(np.dot(arr, weights) / total)
