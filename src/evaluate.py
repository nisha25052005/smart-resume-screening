# src/evaluate.py
import os
import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(__file__), '..')
PREP_CSV = os.path.join(ROOT, 'data', 'resume_texts_preprocessed.csv')
TFIDF_PATH = os.path.join(ROOT, 'models', 'tfidf.joblib')
LOGREG_PATH = os.path.join(ROOT, 'models', 'logreg_tfidf.joblib')

def evaluate():
    labels_file = os.path.join(ROOT, 'data', 'labels.csv')
    if not os.path.exists(labels_file):
        print("labels.csv missing in data/. Add resume_id,label")
        return
    df = pd.read_csv(PREP_CSV)
    labels = pd.read_csv(labels_file)
    df = df.merge(labels[['resume_id','label']], on='resume_id', how='left').dropna(subset=['label'])
    mapping = {'Not':0,'Moderate':1,'Highly':2}
    y_true = df['label'].map(mapping).astype(int)
    tfidf = joblib.load(TFIDF_PATH)
    model = joblib.load(LOGREG_PATH)
    X = tfidf.transform(df['text_prep'].tolist())
    y_pred = model.predict(X)
    print(classification_report(y_true, y_pred, target_names=['Not','Moderate','Highly']))
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Not','Moderate','Highly'], yticklabels=['Not','Moderate','Highly'])
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.show()

if __name__ == "__main__":
    evaluate()
