# ELC Real-Time Data Analysis — Sentiment Analyzer

**Student:** Shivam Dalal  
**Roll No.:** 1024240141  
**Group size:** 1

## Project
A near-real-time text sentiment analyzer. It classifies a user-entered review as Positive or Negative using TF-IDF features and Logistic Regression.

## Files
- `train_model.py` — downloads UCI data, performs EDA, trains and evaluates the model, saves plots/metrics/model.
- `preprocessing_all_modalities.py` — demonstrates preprocessing for text, image, audio, and EEG/ECG.
- `app.py` — Streamlit interface for interactive inference and live session monitoring.
- `requirements.txt` — dependencies.
- `sentiment_model.joblib` — created after training.
- `outputs/` — created after training (metrics, plots, classification report).

## Setup (Windows PowerShell)
```powershell
cd path\to\ELC_Real_Time_Sentiment_Project
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```
Open the local URL printed by Streamlit (normally http://localhost:8501).

## Dataset
UCI Sentiment Labelled Sentences, 3,000 labelled sentences from Amazon, IMDb and Yelp. Labels: 0 = Negative, 1 = Positive. Dataset page: https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences

## Important submission checklist
1. Run `python train_model.py` while connected to the internet.
2. Copy the actual metrics from `outputs/metrics.json` into the report.
3. Run the Streamlit app and capture screenshots of: (a) app home, (b) positive prediction, (c) negative prediction, (d) session summary.
4. Perform the three Module 6 experiments and record the model's actual outputs. Do not invent metrics or screenshots.
5. Add the generated plots from `outputs/` to the report and export the final report to PDF.

The included report is a structured draft. The model metrics and live screenshots must be generated on the machine where the code is run; they are intentionally not fabricated.
