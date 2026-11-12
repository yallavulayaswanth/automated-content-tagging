import pandas as pd

df = pd.read_csv("sample_data/blogs.csv")
aliases = {
    "Python":["python","pandas","scikit"],
    "API Development":["api","rest","endpoint"],
    "Application Security":["security","secure","vulnerabil"],
    "Machine Learning":["machine learning","classification","model"],
    "Data Science":["data science","dataset","statistics"],
    "Data Analysis":["data analysis","tabular","statistics"],
    "Data Visualization":["visualization","charts","plots","dashboard"],
    "Web Development":["web application","web applications","streamlit"],
    "Deep Learning":["deep learning","neural network"],
    "NLP":["nlp","text"]
}

def suggest(text):
    text=text.lower()
    return [tag for tag, words in aliases.items() if any(w in text for w in words)][:5]

for _, row in df.head().iterrows():
    print(row.post_id, "=>", suggest(row.title + " " + row.body))
