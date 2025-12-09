# src/features.py
import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), '..')
DATA_CSV = os.path.join(ROOT, 'data', 'resume_texts.csv')
PREP_CSV = os.path.join(ROOT, 'data', 'resume_texts_preprocessed.csv')
TFIDF_PATH = os.path.join(ROOT, 'models', 'tfidf.joblib')
SBERT_PATH = os.path.join(ROOT, 'models', 'sbert.joblib')

os.makedirs(os.path.join(ROOT, 'models'), exist_ok=True)

from preprocess import preprocess_text

def build_preprocessed_csv():
    df = pd.read_csv(DATA_CSV)
    df['text'] = df['text'].fillna('')
    df['text_prep'] = df['text'].apply(preprocess_text)
    df.to_csv(PREP_CSV, index=False)
    print("Saved preprocessed:", PREP_CSV)
    return df

def build_tfidf(docs, max_features=15000):
    tfidf = TfidfVectorizer(max_features=max_features, ngram_range=(1,2))
    X = tfidf.fit_transform(docs)
    joblib.dump(tfidf, TFIDF_PATH)
    print("Saved TFIDF at", TFIDF_PATH)
    return tfidf, X

def build_sbert(docs, model_name='paraphrase-MiniLM-L6-v2'):
    sbert = SentenceTransformer(model_name)
    emb = sbert.encode(docs, show_progress_bar=True, convert_to_numpy=True)
    joblib.dump(sbert, SBERT_PATH)
    print("Saved SBERT at", SBERT_PATH)
    return sbert, emb

if __name__ == "__main__":
    df = build_preprocessed_csv()
    docs = df['text_prep'].tolist()
    if len(docs) > 0:
        build_tfidf(docs)
        # optionally build embeddings (can be slow)
        # build_sbert(docs)
