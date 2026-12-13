"""Streamlit web app - E-commerce Product Category Classifier.

Run locally:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from text_utils import clean_text

BASE = Path(__file__).parent
MODELS = BASE / "models"
OUTPUTS = BASE / "outputs"

ICONS = {"Books": "📚", "Electronics": "🔌", "Household": "🏠",
         "Clothing & Accessories": "👕"}

EXAMPLES = {
    "Laptop": "HP 15s 11th Gen Intel Core i5 laptop 8GB RAM 512GB SSD 15.6 inch "
              "full HD display Windows 11 with backlit keyboard",
    "Novel": "A gripping bestselling novel by an award winning author about love, "
             "war and loss. Paperback edition with 350 pages.",
    "T-shirt": "Men's cotton round neck half sleeve printed t-shirt, comfortable "
               "regular fit, machine washable, available in multiple sizes",
    "Kitchen item": "Stainless steel non-stick frying pan with heat resistant "
                    "handle, suitable for gas stove, kitchen cookware set",
}

st.set_page_config(page_title="Product Category Classifier", page_icon="🛒",
                   layout="centered")


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODELS / "best_model.pkl")
    vectorizer = joblib.load(MODELS / "tfidf_vectorizer.pkl")
    meta = json.loads((MODELS / "metadata.json").read_text())
    return model, vectorizer, meta


model, vectorizer, meta = load_artifacts()

# ------------------------------------------------------------------ header
st.title("🛒 E-commerce Product Classifier")
st.write("Paste a product title or description and the model will tell you "
         "which category it belongs to: **Electronics, Household, Books** or "
         "**Clothing & Accessories**.")

# -------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("About")
    best = meta["best_model"]
    m = meta["metrics"][best]
    st.write(f"**Model:** {best}")
    st.write("**Text representation:** TF-IDF (1-2 word n-grams)")
    st.metric("Test accuracy", f"{m['Accuracy'] * 100:.2f}%")
    st.metric("Macro F1-score", f"{m['F1 (macro)'] * 100:.2f}%")
    st.caption(f"Trained on {meta['n_train']:,} unique product descriptions.")
    st.divider()
    st.caption("Dataset: Gautam (2019), E-commerce text dataset v2, Zenodo. "
               "doi.org/10.5281/zenodo.3355823")
    st.caption("Mishaym Iqbal | FA24-BD-051 | Section A")

# --------------------------------------------------------------- input
if "text" not in st.session_state:
    st.session_state["text"] = ""

st.write("**Try an example:**")
cols = st.columns(len(EXAMPLES))
for col, (label, example) in zip(cols, EXAMPLES.items()):
    if col.button(label, width="stretch"):
        st.session_state["text"] = example

user_text = st.text_area("Product description", key="text", height=150,
                         placeholder="e.g. Wireless Bluetooth headphones with "
                                     "noise cancellation and 30 hour battery...")

if st.button("Predict category", type="primary", width="stretch"):
    cleaned = clean_text(user_text)
    if not cleaned:
        st.warning("Please enter some product text (letters, not only numbers "
                   "or symbols).")
    else:
        X = vectorizer.transform([cleaned])
        probs = model.predict_proba(X)[0]
        order = probs.argsort()[::-1]
        top = model.classes_[order[0]]
        conf = probs[order[0]]

        st.success(f"### {ICONS.get(top, '')} Predicted category: **{top}**")
        st.metric("Confidence", f"{conf * 100:.1f}%")
        if conf < 0.60:
            st.info("The model is not very sure about this one. The text may "
                    "be outside the four categories this model was trained on.")

        st.write("**Probability for each class**")
        prob_df = (pd.DataFrame({"Category": model.classes_, "Probability": probs})
                   .sort_values("Probability", ascending=False)
                   .set_index("Category"))
        st.bar_chart(prob_df)
        st.dataframe(prob_df.style.format({"Probability": "{:.2%}"}),
                     width="stretch")

        with st.expander("What the model actually saw (after cleaning)"):
            st.code(cleaned)

# -------------------------------------------------------- model results
with st.expander("📊 Model evaluation results"):
    st.dataframe(pd.DataFrame(meta["metrics"]).T[
        ["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"]
    ].style.format("{:.4f}"), width="stretch")
    cm_img = OUTPUTS / "confusion_matrices.png"
    if cm_img.exists():
        st.image(str(cm_img), caption="Confusion matrices on the test set")

st.caption("Limitation: the model only knows 4 categories, so any text will be "
           "forced into one of them.")
