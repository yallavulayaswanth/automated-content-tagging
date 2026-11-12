import joblib

model = joblib.load("models/tfidf_multilabel.joblib")
mlb = joblib.load("models/tag_binarizer.joblib")

title = input("Blog title: ")
body = input("Blog body: ")
tags = mlb.inverse_transform(model.predict([title + " " + body]))[0]

print("\nSuggested tags:")
for tag in tags[:5]:
    print("-", tag)
