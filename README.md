# E-commerce Product Text Classification

**NLP Semester Project - Multiclass Text Classification and Deployment**
Mishaym Iqbal | FA24-BD-051 | Section A

Given a product title/description, the app predicts its category:
**Electronics, Household, Books, Clothing & Accessories** and shows the probability of every class.

- **Live app:** https://ecommerce-text-classifier1-kfxyy3g3fbx2kwyah8thcj.streamlit.app/
- **Dataset:** Gautam (2019), *E commerce text dataset (version 2)*, Zenodo - https://doi.org/10.5281/zenodo.3355823
  (Kaggle copy: https://www.kaggle.com/datasets/saurabhshahane/ecommerce-text-classification)
- **Input column:** `text`  **Target column:** `label` (4 classes, CSV has no header)

## Data checks
| | |
|---|---|
| Raw rows | 50,425 |
| Missing values | 1 (text) |
| Duplicate rows | 22,622 (45%) |
| Rows used (after cleaning) | 27,800 |
| Train / test | 22,240 / 5,560 (stratified 80/20) |

## Pipeline
1. Load data, show info and class distribution
2. Remove missing values and duplicates (before splitting, to avoid data leakage)
3. Clean text: lowercase, remove URLs/HTML, punctuation, digits, stopwords, 1-letter tokens (`text_utils.py`)
4. TF-IDF (unigrams + bigrams, 100k features)
5. Train Multinomial Naive Bayes, Logistic Regression, Linear SVM (calibrated)
6. Evaluate: accuracy, precision, recall, F1, confusion matrix
7. Save best model + vectorizer with `joblib`
8. Streamlit app (`app.py`)

## Results (test set, 5,560 samples)
| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| Multinomial Naive Bayes | 0.9495 | 0.9524 | 0.9477 | 0.9498 |
| **Logistic Regression** | **0.9628** | **0.9632** | **0.9622** | **0.9627** |
| Linear SVM | 0.9621 | 0.9633 | 0.9603 | 0.9618 |

Best model: **Logistic Regression** (highest macro F1, good probabilities). Confusion matrices: `outputs/confusion_matrices.png`.

## Run locally
```bash
pip install -r requirements.txt
python train.py            # optional: retrain, regenerates models/ and outputs/
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
1. Push this folder to a GitHub repository
2. Go to https://share.streamlit.io -> New app -> select the repo, branch `main`, main file `app.py`
3. Deploy and copy the link

## Files
```
app.py                 Streamlit web app
train.py               full training + evaluation script
notebook.ipynb         same pipeline as a notebook, with outputs
text_utils.py          shared cleaning function (used by train.py and app.py)
data/                  dataset
models/                best_model.pkl, tfidf_vectorizer.pkl, metadata.json (+ other models)
outputs/               charts, reports, comparison table
requirements.txt
```

## Limitations
The model knows only 4 categories, so any input is forced into one of them. Trained on English product text only.
