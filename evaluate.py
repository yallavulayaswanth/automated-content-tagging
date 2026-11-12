import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# -----------------------------
# 1. Load dataset
# -----------------------------

df = pd.read_csv("sample_data/blogs.csv")

df["text"] = df["title"].fillna("") + " " + df["body"].fillna("")

df["tags"] = df["tags"].apply(
    lambda x: [tag.strip() for tag in x.split("|")]
)

# -----------------------------
# 2. Convert tags to binary form
# -----------------------------

mlb = MultiLabelBinarizer()

y = mlb.fit_transform(df["tags"])

X = df["text"]

# -----------------------------
# 3. Train/test split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)

# -----------------------------
# 4. TF-IDF
# -----------------------------

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    stop_words="english"
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# -----------------------------
# 5. Train model
# -----------------------------

model = OneVsRestClassifier(
    LogisticRegression(max_iter=1000)
)

model.fit(X_train_vec, y_train)

# -----------------------------
# 6. Predictions
# -----------------------------

y_pred = model.predict(X_test_vec)

# -----------------------------
# 7. Metrics
# -----------------------------

precision_micro = precision_score(
    y_test,
    y_pred,
    average="micro",
    zero_division=0
)

recall_micro = recall_score(
    y_test,
    y_pred,
    average="micro",
    zero_division=0
)

f1_micro = f1_score(
    y_test,
    y_pred,
    average="micro",
    zero_division=0
)

f1_macro = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

print("\n==============================")
print("MODEL EVALUATION")
print("==============================")

print(f"Micro Precision : {precision_micro:.4f}")
print(f"Micro Recall    : {recall_micro:.4f}")
print(f"Micro F1 Score  : {f1_micro:.4f}")
print(f"Macro F1 Score  : {f1_macro:.4f}")

print("\n==============================")
print("CLASSIFICATION REPORT")
print("==============================")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=mlb.classes_,
        zero_division=0
    )
)