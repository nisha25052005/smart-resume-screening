# src/api.py
import os
from fastapi import FastAPI, UploadFile, File
import uvicorn
import joblib
import tempfile
from data_ingest import extract_resume_text
from preprocess import preprocess_text
from model_utils import load_models, score_from_probas, map_class_to_label

app = FastAPI(title="Resume Screening API")

tfidf, model = load_models()

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    suffix = os.path.splitext(file.filename)[1]
    data = await file.read()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(data)
    tmp.flush()
    tmp.close()
    raw_text = extract_resume_text(tmp.name)
    text = preprocess_text(raw_text)
    x = tfidf.transform([text])
    probas = model.predict_proba(x)[0].tolist()
    pred_class = int(model.predict(x)[0])
    score = score_from_probas(probas)
    return {
        "suitability_score": round(score, 2),
        "predicted_label": map_class_to_label(pred_class),
        "class_probabilities": probas
    }

if __name__ == "__main__":
    uvicorn.run("src.api:app", host="0.0.0.0", port=8000, reload=True)
