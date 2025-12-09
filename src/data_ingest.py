# src/data_ingest.py
import os
import csv
import pandas as pd
from docx import Document
import pdfplumber

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
RESUMES_DIR = os.path.join(DATA_DIR, 'resumes')
OUT_CSV = os.path.join(DATA_DIR, 'resume_texts.csv')

def pdf_to_text(path):
    text = ""
    try:
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    text += t + "\n"
    except Exception as e:
        print(f"pdf read error {path}: {e}")
    return text

def docx_to_text(path):
    try:
        doc = Document(path)
        return "\n".join([p.text for p in doc.paragraphs])
    except Exception as e:
        print(f"docx read error {path}: {e}")
        return ""

def extract_resume_text(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    if ext == '.pdf':
        return pdf_to_text(file_path)
    elif ext in ['.docx', '.doc']:
        return docx_to_text(file_path)
    else:
        # try to read as text
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except:
            return ""

def main():
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    rows = []
    if not os.path.exists(RESUMES_DIR):
        print("Resumes folder not found:", RESUMES_DIR)
        return
    files = [f for f in os.listdir(RESUMES_DIR) if not f.startswith('.')]
    for fname in files:
        path = os.path.join(RESUMES_DIR, fname)
        text = extract_resume_text(path)
        rows.append({'resume_id': fname, 'text': text})
        print("Processed:", fname)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print("Saved:", OUT_CSV)

if __name__ == "__main__":
    main()
