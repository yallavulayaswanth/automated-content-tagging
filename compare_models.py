import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import precision_score, recall_score, f1_score
import joblib, os

df = pd.read_csv("data/final_blogs.csv")
df["text"] = df["title"].fillna("") + " " + df["body"].fillna("")
df["tag_list"] = df["tags"].fillna("").apply(lambda x: [t.strip() for t in x.split("|") if t.strip()])

mlb = MultiLabelBinarizer()
Y = mlb.fit_transform(df["tag_list"])
tag_names = list(mlb.classes_)

X_train, X_test, Y_train, Y_test = train_test_split(df["text"], Y, test_size=0.3, random_state=42)

# Model 1: TF-IDF + Logistic Regression
tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
X_tr_tf = tfidf.fit_transform(X_train)
X_te_tf = tfidf.transform(X_test)
clf_tf = OneVsRestClassifier(LogisticRegression(max_iter=1000))
clf_tf.fit(X_tr_tf, Y_train)
Y_pred_tf = (clf_tf.predict_proba(X_te_tf) >= 0.30).astype(int)

# Model 2: Semantic LSA Embeddings + Cosine Similarity
TAG_DESC = {
    "Python": "Python programming scripting pandas scikit-learn functions syntax",
    "Machine Learning": "Machine learning supervised unsupervised models training classification",
    "Data Science": "Data science analytics statistical modeling insights exploration",
    "Data Analysis": "Data analysis cleaning tabular datasets pandas SQL reporting",
    "NLP": "Natural language processing text tokenization embeddings sentiment",
    "Deep Learning": "Deep learning neural networks layers transformers backpropagation",
    "Web Development": "Web development frontend backend HTML CSS responsive interfaces",
    "API Development": "API development REST GraphQL endpoints HTTP JSON integration",
    "Application Security": "Application security authentication encryption vulnerabilities XSS injection",
    "Data Visualization": "Data visualization charts plots graphs dashboards storytelling"
}
svd = TruncatedSVD(n_components=10, random_state=42)
X_tr_sem = svd.fit_transform(X_tr_tf)
X_te_sem = svd.transform(X_te_tf)
tag_sem = svd.transform(tfidf.transform([TAG_DESC[t] for t in tag_names]))
Y_pred_sem = (cosine_similarity(X_te_sem, tag_sem) >= 0.35).astype(int)

# Save updated models
os.makedirs("models", exist_ok=True)
joblib.dump(clf_tf, "models/tfidf_multilabel.joblib")
joblib.dump(tfidf, "models/tfidf_vectorizer.joblib")
joblib.dump(mlb, "models/tag_binarizer.joblib")
joblib.dump({"vectorizer": tfidf, "svd": svd, "tag_names": tag_names, "tag_semantic": tag_sem}, "models/semantic_lsa.joblib")

print("\n=== FINAL MODEL COMPARISON (data/final_blogs.csv) ===")
print(f"{'Metric':<18} | {'TF-IDF Model':<14} | {'Semantic Model':<14}")
print("-" * 52)
for name, avg in [("Micro Precision", "micro"), ("Micro Recall", "micro"), ("Micro F1", "micro"), ("Macro F1", "macro")]:
    fn = precision_score if "Precision" in name else (recall_score if "Recall" in name else f1_score)
    s_tf = fn(Y_test, Y_pred_tf, average=avg, zero_division=0)
    s_sem = fn(Y_test, Y_pred_sem, average=avg, zero_division=0)
    print(f"{name:<18} | {s_tf:<14.4f} | {s_sem:<14.4f}")