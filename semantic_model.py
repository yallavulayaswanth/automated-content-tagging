import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report
from sklearn.model_selection import train_test_split
import joblib
import os

# 1. Load dataset
df = pd.read_csv("sample_data/blogs.csv")
df["text"] = df["title"].fillna("") + " " + df["body"].fillna("")
df["tag_list"] = df["tags"].fillna("").apply(lambda x: [t.strip() for t in x.split("|") if t.strip()])

# 2. Controlled tag descriptions for semantic matching
TAG_DESCRIPTIONS = {
    "Python": "Python programming language scripting syntax functions libraries",
    "Machine Learning": "Machine learning algorithms supervised unsupervised predictive models training",
    "Data Science": "Data science analytics statistical modeling insights exploration",
    "Data Analysis": "Data analysis cleaning tabular datasets pandas aggregation",
    "NLP": "Natural language processing text analysis tokenization embeddings",
    "Deep Learning": "Deep learning neural networks layers backpropagation computer vision",
    "Web Development": "Web development frontend backend HTML CSS JavaScript web applications",
    "API Development": "API development REST endpoints HTTP requests JSON integration",
    "Application Security": "Application security authentication encryption vulnerabilities protection",
    "Data Visualization": "Data visualization charts plots graphs dashboards storytelling"
}

mlb = MultiLabelBinarizer()
Y = mlb.fit_transform(df["tag_list"])

# 3. Build Latent Semantic Analysis (LSA) Embedding Pipeline
vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
X_tfidf = vectorizer.fit_transform(df["text"])

n_components = min(8, X_tfidf.shape[0] - 1, X_tfidf.shape[1] - 1)
svd = TruncatedSVD(n_components=n_components, random_state=42)
X_semantic = svd.fit_transform(X_tfidf)

# 4. Semantic Cosine Similarity Scoring against Tag Descriptions
tag_names = list(mlb.classes_)
tag_texts = [TAG_DESCRIPTIONS.get(tag, tag) for tag in tag_names]
tag_semantic = svd.transform(vectorizer.transform(tag_texts))

sim_scores = cosine_similarity(X_semantic, tag_semantic)
Y_pred_semantic = (sim_scores >= 0.25).astype(int)

# 5. Evaluate Semantic Model
micro_p = precision_score(Y, Y_pred_semantic, average="micro", zero_division=0)
micro_r = recall_score(Y, Y_pred_semantic, average="micro", zero_division=0)
micro_f1 = f1_score(Y, Y_pred_semantic, average="micro", zero_division=0)
macro_f1 = f1_score(Y, Y_pred_semantic, average="macro", zero_division=0)

print("=== SEMANTIC MODEL (LSA EMBEDDINGS) EVALUATION ===")
print(f"Micro Precision : {micro_p:.4f}")
print(f"Micro Recall    : {micro_r:.4f}")
print(f"Micro F1 Score  : {micro_f1:.4f}")
print(f"Macro F1 Score  : {macro_f1:.4f}\n")
print(classification_report(Y, Y_pred_semantic, target_names=tag_names, zero_division=0))

# 6. Save Semantic Artifacts
os.makedirs("models", exist_ok=True)
joblib.dump({"vectorizer": vectorizer, "svd": svd, "tag_names": tag_names, "tag_semantic": tag_semantic}, "models/semantic_lsa.joblib")
print("Saved semantic model to models/semantic_lsa.joblib")