import os
import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics.pairwise import cosine_similarity

DATA = "data/final_blogs.csv"
MODEL_NAME = "all-MiniLM-L6-v2"
OUTPUT = "models/semantic_sentence_transformer.joblib"
THRESHOLD = 0.30
TOP_K = 5

df = pd.read_csv(DATA)
df["text"] = df["title"].fillna("") + " " + df["body"].fillna("")
df["tag_list"] = df["tags"].fillna("").apply(lambda x: [t.strip() for t in x.split("|")])

mlb = MultiLabelBinarizer()
Y = mlb.fit_transform(df["tag_list"])

train_idx, test_idx = train_test_split(
    np.arange(len(df)), test_size=0.25, random_state=42
)

model = SentenceTransformer(MODEL_NAME)
embeddings = model.encode(
    df["text"].tolist(),
    normalize_embeddings=True,
    show_progress_bar=True
)

prototypes = []
for tag in mlb.classes_:
    ids = [i for i in train_idx if tag in df.iloc[i]["tag_list"]]
    prototypes.append(embeddings[ids].mean(axis=0) if ids else np.zeros(embeddings.shape[1]))

prototypes = np.array(prototypes)
prototypes = prototypes / np.maximum(
    np.linalg.norm(prototypes, axis=1, keepdims=True), 1e-12
)

scores = cosine_similarity(embeddings[test_idx], prototypes)
pred = (scores >= THRESHOLD).astype(int)

print("\n=== Sentence Transformers Evaluation ===")
print("Micro Precision:", round(precision_score(Y[test_idx], pred, average="micro", zero_division=0), 4))
print("Micro Recall:", round(recall_score(Y[test_idx], pred, average="micro", zero_division=0), 4))
print("Micro F1:", round(f1_score(Y[test_idx], pred, average="micro", zero_division=0), 4))
print("Macro F1:", round(f1_score(Y[test_idx], pred, average="macro", zero_division=0), 4))

os.makedirs("models", exist_ok=True)
joblib.dump({
    "model_name": MODEL_NAME,
    "model": model,
    "tag_names": list(mlb.classes_),
    "prototypes": prototypes,
    "threshold": THRESHOLD,
    "top_k": TOP_K
}, OUTPUT)

print("\nSaved:", OUTPUT)