"""E-commerce text classification: data checks, cleaning, TF-IDF, 3 models,
evaluation, and saving the best model + vectorizer.

Run:  python train.py
"""
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from text_utils import clean_text

BASE = Path(__file__).parent
DATA = BASE / "data" / "ecommerceDataset.csv"
OUT = BASE / "outputs"
MODELS = BASE / "models"
OUT.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)
RANDOM_STATE = 42

# ---------------------------------------------------------------- 1. LOAD
# The CSV has no header: column 1 = class label, column 2 = product text.
df = pd.read_csv(DATA, header=None, names=["label", "text"])
print("=== DATASET INFO ===")
df.info()
print("\nClass distribution (raw):\n", df["label"].value_counts())

# -------------------------------------------------- 2. MISSING / DUPLICATES
missing = df.isnull().sum()
n_dup = int(df.duplicated().sum())
print("\nMissing values:\n", missing)
print("Duplicate rows:", n_dup)

raw_counts = df["label"].value_counts()
n_raw = len(df)
df = df.dropna().drop_duplicates().reset_index(drop=True)
print(f"Rows: {n_raw} -> {len(df)} after dropping missing + duplicates")
clean_counts = df["label"].value_counts()
print(clean_counts)

# Class distribution chart (before vs after cleaning)
fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
for a, counts, title in zip(ax, [raw_counts, clean_counts],
                            ["Raw data", "After removing duplicates"]):
    sns.barplot(x=counts.index, y=counts.values, ax=a, hue=counts.index,
                palette="viridis", legend=False)
    a.set_title(title)
    a.set_xlabel("")
    a.set_ylabel("Number of samples")
    a.tick_params(axis="x", rotation=20)
    for i, v in enumerate(counts.values):
        a.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=9)
plt.tight_layout()
plt.savefig(OUT / "class_distribution.png", dpi=150)
plt.close()

# ------------------------------------------------------------ 3. CLEANING
t0 = time.time()
df["clean_text"] = df["text"].apply(clean_text)
print(f"\nCleaning took {time.time() - t0:.1f}s")
# drop rows that became empty after cleaning
empty = (df["clean_text"].str.len() == 0).sum()
df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)
print("Rows that became empty after cleaning (dropped):", empty)
print("\nExample before/after:")
for i in range(2):
    print("RAW  :", df["text"][i][:150])
    print("CLEAN:", df["clean_text"][i][:150], "\n")

# --------------------------------------------------------------- 4. SPLIT
# Duplicates are already removed, so no identical text can leak into the test set.
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"], df["label"], test_size=0.2,
    stratify=df["label"], random_state=RANDOM_STATE)
print(f"Train: {len(X_train)}  Test: {len(X_test)}")

# ------------------------------------------------------------- 5. TF-IDF
vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=100_000,
                             sublinear_tf=True)
Xtr = vectorizer.fit_transform(X_train)   # fit on TRAIN only
Xte = vectorizer.transform(X_test)
print("TF-IDF matrix:", Xtr.shape)

# -------------------------------------------------------------- 6. MODELS
models = {
    "Multinomial Naive Bayes": MultinomialNB(alpha=0.1),
    "Logistic Regression": LogisticRegression(max_iter=1000, C=10,
                                              class_weight="balanced"),
    # LinearSVC has no probabilities, so it is wrapped in a calibrator
    "Linear SVM": CalibratedClassifierCV(
        LinearSVC(C=1.0, class_weight="balanced"), cv=3),
}
classes = sorted(df["label"].unique())
results, fitted, cms = [], {}, {}
for name, model in models.items():
    t0 = time.time()
    model.fit(Xtr, y_train)
    pred = model.predict(Xte)
    row = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision (macro)": precision_score(y_test, pred, average="macro"),
        "Recall (macro)": recall_score(y_test, pred, average="macro"),
        "F1 (macro)": f1_score(y_test, pred, average="macro"),
        "F1 (weighted)": f1_score(y_test, pred, average="weighted"),
        "Train time (s)": time.time() - t0,
    }
    results.append(row)
    fitted[name] = model
    cms[name] = confusion_matrix(y_test, pred, labels=classes)
    print(f"\n===== {name} =====")
    print(classification_report(y_test, pred, digits=4))
    (OUT / f"report_{name.replace(' ', '_')}.txt").write_text(
        classification_report(y_test, pred, digits=4))

res = pd.DataFrame(results).set_index("Model")
res.round(4).to_csv(OUT / "model_comparison.csv")
print("\n=== MODEL COMPARISON ===\n", res.round(4))

# Confusion matrices
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (name, cm) in zip(axes, cms.items()):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False,
                xticklabels=classes, yticklabels=classes)
    ax.set_title(f"{name}\nAccuracy = {res.loc[name, 'Accuracy']:.4f}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.tick_params(axis="x", rotation=25)
plt.tight_layout()
plt.savefig(OUT / "confusion_matrices.png", dpi=150)
plt.close()

# Metric comparison chart
res[["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"]].plot(
    kind="bar", figsize=(10, 5), ylim=(0.85, 1.0), colormap="viridis")
plt.title("Model comparison")
plt.xticks(rotation=0)
plt.ylabel("Score")
plt.tight_layout()
plt.savefig(OUT / "model_comparison.png", dpi=150)
plt.close()

# ------------------------------------------------------ 7. PICK + SAVE BEST
best_name = res["F1 (macro)"].idxmax()
print(f"\nBEST MODEL (highest macro F1): {best_name}")
joblib.dump(fitted[best_name], MODELS / "best_model.pkl", compress=3)
joblib.dump(vectorizer, MODELS / "tfidf_vectorizer.pkl", compress=3)
# also keep the other models so the app can compare them
for name, m in fitted.items():
    joblib.dump(m, MODELS / f"{name.replace(' ', '_').lower()}.pkl", compress=3)

meta = {
    "best_model": best_name,
    "classes": list(fitted[best_name].classes_),
    "n_raw_rows": n_raw,
    "n_missing": int(missing.sum()),
    "n_duplicates": n_dup,
    "n_rows_after_cleaning": len(df),
    "n_train": len(X_train),
    "n_test": len(X_test),
    "metrics": res.round(4).to_dict(orient="index"),
}
(MODELS / "metadata.json").write_text(json.dumps(meta, indent=2))
print("Saved model, vectorizer and metadata to", MODELS)

# Top words per class (for explaining the model) - Logistic Regression
lr = fitted["Logistic Regression"]
feats = np.array(vectorizer.get_feature_names_out())
lines = []
for i, c in enumerate(lr.classes_):
    top = feats[np.argsort(lr.coef_[i])[-12:][::-1]]
    lines.append(f"{c}: {', '.join(top)}")
(OUT / "top_words_per_class.txt").write_text("\n".join(lines))
print("\nTop words per class (Logistic Regression):\n" + "\n".join(lines))
