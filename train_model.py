"""
ELC Real-Time Data Analysis
Train and evaluate a TF-IDF + Logistic Regression sentiment classifier.

Dataset: UCI Sentiment Labelled Sentences (3,000 sentences)
Run: python train_model.py
"""
from pathlib import Path
import re, json, time, urllib.request, zipfile, io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
from sklearn.pipeline import Pipeline
import joblib

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

UCI_ZIP = "https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip"

def load_uci_dataset():
    """Download UCI archive and combine Amazon, IMDb and Yelp sentence files."""
    try:
        req = urllib.request.Request(UCI_ZIP, headers={"User-Agent": "Mozilla/5.0"})
        raw = urllib.request.urlopen(req, timeout=30).read()
        zf = zipfile.ZipFile(io.BytesIO(raw))
        texts, labels, sources = [], [], []
        for filename in zf.namelist():
            low = filename.lower()
            if low.endswith(("_labelled.txt", "_labeled.txt")):
                source = Path(filename).name.replace("_labelled.txt","").replace("_labeled.txt","")
                for line in zf.read(filename).decode("utf-8", errors="replace").splitlines():
                    parts = line.rsplit("\t", 1)
                    if len(parts) == 2 and parts[1].strip() in {"0","1"}:
                        texts.append(parts[0].strip())
                        labels.append(int(parts[1].strip()))
                        sources.append(source)
        if len(texts) < 100:
            raise ValueError("Dataset archive parsed fewer than 100 rows.")
        return pd.DataFrame({"text":texts, "label":labels, "source":sources})
    except Exception as exc:
        # Alternative route using the official UCI repository package.
        try:
            from ucimlrepo import fetch_ucirepo
            ds = fetch_ucirepo(id=331)
            x = ds.data.features.iloc[:,0].astype(str)
            y = ds.data.targets.iloc[:,0].astype(int)
            return pd.DataFrame({"text":x, "label":y, "source":"UCI"})
        except Exception as exc2:
            raise RuntimeError(
                "Could not download UCI data. Check internet access, then rerun. "
                "Alternative: download the ZIP from https://archive.ics.uci.edu/dataset/331/"
                "sentiment+labelled+sentences and place it beside this script as "
                "'sentiment_labelled_sentences.zip'."
            ) from exc2

def clean_text(s):
    s = str(s).lower()
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"[^a-z0-9\s']", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def main():
    df = load_uci_dataset()
    df["clean_text"] = df["text"].map(clean_text)
    df = df[df["clean_text"].str.len() > 0].drop_duplicates("clean_text")
    print("Rows:", len(df))
    print("\nClass counts:\n", df["label"].value_counts().sort_index())
    print("\nSources:\n", df["source"].value_counts())

    # EDA: class distribution
    counts = df["label"].map({0:"Negative",1:"Positive"}).value_counts()
    plt.figure(figsize=(6,4)); counts.reindex(["Negative","Positive"]).plot(kind="bar")
    plt.title("Sentiment class distribution"); plt.ylabel("Number of sentences")
    plt.xticks(rotation=0); plt.tight_layout(); plt.savefig(OUT/"class_distribution.png", dpi=160); plt.close()

    # EDA: sentence length
    df["word_count"] = df["clean_text"].str.split().str.len()
    plt.figure(figsize=(7,4)); plt.hist(df["word_count"], bins=20, edgecolor="black")
    plt.title("Sentence word-count distribution"); plt.xlabel("Words per sentence"); plt.ylabel("Frequency")
    plt.tight_layout(); plt.savefig(OUT/"sentence_length.png", dpi=160); plt.close()

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["label"], test_size=0.20, random_state=42, stratify=df["label"]
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1,2), max_features=10000,
                                  min_df=2, stop_words="english", sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight=None, random_state=42))
    ])
    start = time.perf_counter()
    model.fit(X_train, y_train)
    train_seconds = time.perf_counter() - start

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    metrics = {
        "dataset": "UCI Sentiment Labelled Sentences",
        "records_after_cleaning": int(len(df)),
        "train_records": int(len(X_train)),
        "test_records": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, test_pred)),
        "precision": float(precision_score(y_test, test_pred, zero_division=0)),
        "recall": float(recall_score(y_test, test_pred, zero_division=0)),
        "f1": float(f1_score(y_test, test_pred, zero_division=0)),
        "train_accuracy": float(accuracy_score(y_train, train_pred)),
        "test_accuracy": float(accuracy_score(y_test, test_pred)),
        "training_time_seconds": float(train_seconds),
        "labels": {"0":"Negative", "1":"Positive"}
    }
    cm = confusion_matrix(y_test, test_pred, labels=[0,1])
    metrics["confusion_matrix_labels_negative_positive"] = cm.tolist()
    (OUT/"metrics.json").write_text(json.dumps(metrics, indent=2))
    (OUT/"classification_report.txt").write_text(classification_report(
        y_test, test_pred, target_names=["Negative","Positive"], zero_division=0))
    plt.figure(figsize=(5,4)); plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix"); plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.xticks([0,1],["Negative","Positive"]); plt.yticks([0,1],["Negative","Positive"])
    for (i,j),v in np.ndenumerate(cm): plt.text(j,i,str(v),ha="center",va="center")
    plt.tight_layout(); plt.savefig(OUT/"confusion_matrix.png", dpi=160); plt.close()

    joblib.dump(model, ROOT/"sentiment_model.joblib")
    print("\nMETRICS")
    print(json.dumps(metrics, indent=2))
    print("\nClassification report:\n", (OUT/"classification_report.txt").read_text())
    print("\nSaved model and plots. Start app with: streamlit run app.py")

if __name__ == "__main__":
    main()
