import pandas as pd
import numpy as np
import joblib
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv("data/final_blogs.csv")
df["text"] = df["title"].fillna("") + " " + df["body"].fillna("")
df["tag_list"] = df["tags"].fillna("").apply(
    lambda x: [t.strip() for t in x.split("|")]
)

mlb = MultiLabelBinarizer()
Y = mlb.fit_transform(df["tag_list"])

train_idx, test_idx = train_test_split(
    np.arange(len(df)), test_size=0.25, random_state=42
)

# TF-IDF
vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

X = vectorizer.fit_transform(df["text"])
clf = OneVsRestClassifier(
    LogisticRegression(max_iter=1000)
)
clf.fit(X[train_idx], Y[train_idx])

tfidf_scores = clf.predict_proba(X[test_idx])
tfidf_pred = (tfidf_scores >= 0.30).astype(int)

# Sentence Transformer
model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(
    df["text"].tolist(),
    normalize_embeddings=True
)

prototypes = []

for tag in mlb.classes_:
    ids = [
        i for i in train_idx
        if tag in df.iloc[i]["tag_list"]
    ]
    prototypes.append(
        embeddings[ids].mean(axis=0)
    )

prototypes = np.array(prototypes)

prototypes = prototypes / np.maximum(
    np.linalg.norm(prototypes, axis=1, keepdims=True),
    1e-12
)

scores = cosine_similarity(
    embeddings[test_idx],
    prototypes
)

semantic_pred = (scores >= 0.30).astype(int)


def metrics(y_true, y_pred):
    return [
        precision_score(
            y_true, y_pred,
            average="micro",
            zero_division=0
        ),
        recall_score(
            y_true, y_pred,
            average="micro",
            zero_division=0
        ),
        f1_score(
            y_true, y_pred,
            average="micro",
            zero_division=0
        ),
        f1_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        )
    ]


tfidf = metrics(Y[test_idx], tfidf_pred)
semantic = metrics(Y[test_idx], semantic_pred)

print("\n=== FINAL MODEL COMPARISON ===")
print("Metric          | TF-IDF | Sentence Transformer")
print("-----------------------------------------------")

names = [
    "Micro Precision",
    "Micro Recall",
    "Micro F1",
    "Macro F1"
]

for name, a, b in zip(names, tfidf, semantic):
    print(
        f"{name:<16}| {a:.4f} | {b:.4f}"
    )