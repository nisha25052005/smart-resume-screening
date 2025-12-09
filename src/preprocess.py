# src/preprocess.py
import re
import spacy
import os

nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.replace('\n', ' ')
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^A-Za-z0-9\.\,\-\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip().lower()

def lemmatize(text: str) -> str:
    doc = nlp(text)
    lemmas = [token.lemma_ for token in doc if token.is_alpha and not token.is_stop]
    return " ".join(lemmas)

def preprocess_text(text: str) -> str:
    text = clean_text(text)
    text = lemmatize(text)
    return text

# quick test
if __name__ == "__main__":
    s = "Experienced ML engineer. Worked on CNNs, PyTorch, and AWS. Contact: example@mail.com"
    print(preprocess_text(s))
