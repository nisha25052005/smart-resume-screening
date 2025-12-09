

#  **Smart Resume Screening System**

A machine-learning powered tool that scores resumes (PDF/DOCX) based on suitability for a job role.
Built using **FastAPI backend**, **Streamlit frontend**, and **TF-IDF + Logistic Regression** ML model.

---

##  **Features**

* Upload **PDF or DOCX** resumes
* Automatic **text extraction**
* ML model predicts:

  * **Not Suitable**
  * **Moderately Suitable**
  * **Highly Suitable**
* Generates a **0–100 suitability score**
* Clean UI built with **Streamlit**
* Fast, lightweight API using **FastAPI**

---

##  **Project Structure**

```
smart-resume-screening/
│
├── data/
│   ├── resumes/          # training PDFs
│   ├── labels.csv        # labels for training
│
├── models/
│   ├── tfidf.joblib
│   ├── logreg_tfidf.joblib
│
├── src/
│   ├── api.py
│   ├── data_ingest.py
│   ├── features.py
│   ├── preprocess.py
│   ├── train.py
│   ├── model_utils.py
│   ├── app_streamlit.py
│
├── requirements.txt
└── README.md
```

---

#  **1. Setup Instructions**

##  **Step 1 — Clone the repository**

```bash
git clone https://github.com/nisha25052005/smart-resume-screening.git
cd smart-resume-screening
```

---

##  **Step 2 — Create a virtual environment**

```bash
python -m venv venv
```

Activate it:

### Windows:

```bash
venv\Scripts\activate
```

### Mac / Linux:

```bash
source venv/bin/activate
```

---

##  **Step 3 — Install dependencies**

```bash
pip install -r requirements.txt
```

---

#  **2. Training the ML Model (Optional)**

If you want to retrain the model:

### Step 1 — Extract text from PDFs

```bash
python src/data_ingest.py
```

### Step 2 — Generate TF-IDF vectors

```bash
python src/features.py
```

### Step 3 — Train the model

```bash
python src/train.py
```

This will generate:

* `models/tfidf.joblib`
* `models/logreg_tfidf.joblib`

---

#  **3. Run the Backend (FastAPI)**

```bash
python -m uvicorn api:app --reload --port 8000 --app-dir src
```

API will run at:

 [http://127.0.0.1:8000](http://127.0.0.1:8000)
 API Docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

#  **4. Run the Frontend (Streamlit)**

Open a second terminal (keep API running), activate venv again, and run:

```bash
streamlit run src/app_streamlit.py
```

Streamlit UI will run at:

 [http://localhost:8501](http://localhost:8501)

Upload a resume and instantly get:

* Suitability score
* Predicted label
* Probability distribution

---

#  **5. API Example (cURL)**

```bash
curl -X POST "http://127.0.0.1:8000/predict/" ^
  -F "file=@resume.pdf"
```

---

#  **Troubleshooting**

###  Streamlit says “Cannot reach API”

* Make sure FastAPI is running on **port 8000**
* Restart API:

  ```bash
  python -m uvicorn api:app --reload --port 8000 --app-dir src
  ```

###  500 Internal Server Error

Usually caused by:

* Missing model files inside `/models`
* PDF text extraction failure
  Fix: Retrain using `train.py`.

###  ModuleNotFoundError

Use the correct relative imports inside `src/api.py`:

```python
from .data_ingest import extract_resume_text
from .preprocess import preprocess_text
from .model_utils import load_models, score_from_probas, map_class_to_label
```



