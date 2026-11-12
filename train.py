import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

df = pd.read_csv("sample_data/blogs.csv")
df["text"] = df["title"].fillna("") + " " + df["body"].fillna("")
df["tag_list"] = df["tags"].fillna("").apply(lambda x: [t.strip() for t in x.split("|") if t.strip()])

mlb = MultiLabelBinarizer()
Y = mlb.fit_transform(df["tag_list"])
X_train, X_test, y_train, y_test = train_test_split(df["text"], Y, test_size=0.3, random_state=42)

model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1,2))),
    ("clf", OneVsRestClassifier(LogisticRegression(max_iter=1000)))
])
model.fit(X_train, y_train)
pred = model.predict(X_test)

print(classification_report(y_test, pred, target_names=mlb.classes_, zero_division=0))

Path("models").mkdir(exist_ok=True)
joblib.dump(model, "models/tfidf_multilabel.joblib")
joblib.dump(mlb, "models/tag_binarizer.joblib")
print("Saved models.")
