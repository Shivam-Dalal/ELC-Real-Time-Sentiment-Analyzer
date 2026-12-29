"""
Real-time / interactive sentiment inference app.
First run: python train_model.py
Then: streamlit run app.py
"""
import time
from pathlib import Path
import pandas as pd
import streamlit as st
import joblib

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT/"sentiment_model.joblib"

st.set_page_config(page_title="Live Sentiment Monitor", page_icon="📊", layout="wide")
st.title("Real-Time Text Sentiment Analyzer")
st.caption("Near-real-time inference on user-entered text using a trained TF-IDF + Logistic Regression model.")

if not MODEL_PATH.exists():
    st.error("Model not found. Run `python train_model.py` first.")
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)
model = load_model()

if "history" not in st.session_state:
    st.session_state.history = []

text = st.text_area("Enter a review / sentence", placeholder="Example: The service was quick and the food was excellent.")
if st.button("Analyze sentiment", type="primary") and text.strip():
    t0 = time.perf_counter()
    pred = int(model.predict([text])[0])
    probs = model.predict_proba([text])[0]
    latency_ms = (time.perf_counter()-t0)*1000
    label = "Positive" if pred == 1 else "Negative"
    confidence = float(max(probs))
    st.session_state.history.append({
        "Text":text, "Prediction":label, "Confidence":confidence,
        "Latency (ms)":latency_ms
    })
    st.success(f"Prediction: {label} | Model confidence: {confidence:.1%} | Latency: {latency_ms:.2f} ms")
    st.progress(confidence)

left, right = st.columns(2)
with left:
    st.subheader("Quick AI exploration")
    samples = [
        "The product is excellent and I would happily buy it again.",
        "The experience was terrible, slow, and disappointing.",
        "This is sick!!! 🔥",
        "I expected more, but it was just okay."
    ]
    for s in samples:
        if st.button(s, key="sample_"+str(samples.index(s))):
            t0=time.perf_counter(); p=int(model.predict([s])[0]); pr=model.predict_proba([s])[0]
            ms=(time.perf_counter()-t0)*1000
            st.session_state.history.append({"Text":s,"Prediction":"Positive" if p else "Negative",
                "Confidence":float(max(pr)),"Latency (ms)":ms})
            st.rerun()
with right:
    st.subheader("Live session summary")
    if st.session_state.history:
        hist = pd.DataFrame(st.session_state.history)
        st.metric("Predictions this session", len(hist))
        st.metric("Average inference latency", f"{hist['Latency (ms)'].mean():.2f} ms")
        st.bar_chart(hist["Prediction"].value_counts())
        st.dataframe(hist.iloc[::-1], use_container_width=True)
        if st.button("Clear session history"):
            st.session_state.history=[]
            st.rerun()
    else:
        st.info("Submit a sentence to populate the live monitoring panel.")

st.divider()
st.caption("Note: This educational model predicts only Positive or Negative. It is not a human-level sentiment or safety assessment.")
