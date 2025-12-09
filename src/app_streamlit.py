# src/app_streamlit.py
import streamlit as st
import requests
from PIL import Image
import io

API_URL = "http://localhost:8000/predict/"

st.set_page_config(page_title="Smart Resume Screening", layout="centered")
st.title("Smart Resume Screening")
st.write("Upload a resume (PDF or DOCX) to get a suitability score.")

uploaded_file = st.file_uploader("Upload resume", type=["pdf","docx"])

if uploaded_file is not None:
    with st.spinner("Sending to API..."):
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
        try:
            res = requests.post(API_URL, files=files, timeout=30)
            if res.status_code == 200:
                data = res.json()
                st.metric("Suitability Score", f"{data['suitability_score']}/100")
                st.write("Predicted label:", data['predicted_label'])
                st.write("Class probabilities:", data['class_probabilities'])
            else:
                st.error(f"API error: {res.status_code} - {res.text}")
        except Exception as e:
            st.error("Failed to reach API. Make sure it is running. Error: " + str(e))
