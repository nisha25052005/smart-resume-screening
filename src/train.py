# src/train.py
import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), '..')
PREP_CSV = os.path.join(ROOT, 'data', 'resume_texts_preprocessed.csv')
TFIDF_PATH = os.path.join(ROOT, 'models', 'tfidf.joblib')
LOGREG_PATH = os.path.join(ROOT, 'models', 'logreg_tfidf.joblib')
RF_PATH = os.path.join(ROOT, 'models', 'rf_sbert.joblib')

def load_labelled_df(label_path=None):
    # labels.csv expected: resume_id,job_id,label (labels: Highly,Moderate,Not)
    labels_file = os.path.join(ROOT, 'data', 'labels.csv')
    if not os.path.exists(labels_file):
        raise FileNotFoundError("labels.csv not found. Create data/labels.csv with columns resume_id,label")
    labels = pd.read_csv(labels_file)
    df = pd.read_csv(PREP_CSV)
    df = df.merge(labels[['resume_id', 'label']], on='resume_id', how='left')
    df['label'] = df['label'].fillna('Not')
    df = df[df['text_prep'].notnull()]
    return df

def encode_labels(y_series):
    mapping = {'Not':0, 'Moderate':1, 'Highly':2}
    return y_series.map(mapping).astype(int)

def train_tfidf_baseline():
    print("Loading data...")
    df = load_labelled_df()
    X_texts = df['text_prep'].tolist()
    y = encode_labels(df['label'])
    tfidf = joblib.load(TFIDF_PATH)
    X = tfidf.transform(X_texts)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print("Training Logistic Regression...")
    lr = LogisticRegression(max_iter=2000)
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_val)
    print(classification_report(y_val, y_pred))
    joblib.dump(lr, LOGREG_PATH)
    print("Saved logreg model at", LOGREG_PATH)

def train_embeddings_rf():
    # Requires sbert model saved and computing embeddings; included as optional
    sbert_path = os.path.join(ROOT, 'models', 'sbert.joblib')
    if not os.path.exists(sbert_path):
        print("SBERT model not found. Run features.build_sbert first or skip.")
        return
    import joblib
    sbert = joblib.load(sbert_path)
    df = load_labelled_df()
    X_texts = df['text_prep'].tolist()
    y = encode_labels(df['label'])
    print("Computing embeddings (may take time)...")
    X_emb = sbert.encode(X_texts, convert_to_numpy=True, show_progress_bar=True)
    X_train, X_val, y_train, y_val = train_test_split(X_emb, y, test_size=0.2, random_state=42, stratify=y)
    rf = RandomForestClassifier(n_estimators=200)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_val)
    print(classification_report(y_val, y_pred))
    joblib.dump(rf, RF_PATH)
    print("Saved RF model at", RF_PATH)

if __name__ == "__main__":
    train_tfidf_baseline()
    # train_embeddings_rf()  # optional - enable if SBERT exists
