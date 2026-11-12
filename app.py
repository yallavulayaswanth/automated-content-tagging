import streamlit as st
import pandas as pd
import joblib
from datetime import datetime
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI Blog Tagging System", layout="wide")
st.title("Automated Content Tagging for Blogs")
st.caption("Model: Semantic (LSA Embeddings) | Human-in-the-Loop Editorial Workflow")

@st.cache_resource
def load_semantic():
    return joblib.load("models/semantic_lsa.joblib")

art = load_semantic()
vectorizer, svd, tag_names, tag_semantic = art["vectorizer"], art["svd"], art["tag_names"], art["tag_semantic"]

col1, col2 = st.columns([2, 1])
with col1:
    post_id = st.text_input("Post ID", value="POST-001")
    title = st.text_input("Blog Title", value="Python Data Analysis with Pandas")
    body = st.text_area(
        "Blog Article",
        height=160,
        value="Python and pandas are widely used for data analysis. This article explains how to clean datasets, calculate statistics, and visualize data using Python."
    )
with col2:
    threshold = st.slider("Confidence Threshold", 0.10, 0.90, 0.30, 0.05)
    st.info(f"**Model:** Semantic\n\n**Confidence Threshold:** {threshold:.2f}")

if st.button("Generate Tag Suggestions", type="primary"):
    text = f"{title} {body}".strip()
    vec = svd.transform(vectorizer.transform([text]))
    scores = cosine_similarity(vec, tag_semantic)[0]
    ranked = sorted(zip(tag_names, scores), key=lambda x: x[1], reverse=True)
    top5 = [(t, float(s)) for t, s in ranked if s >= threshold][:5]
    st.session_state["suggestions"] = top5

if "suggestions" in st.session_state:
    st.subheader("1. Suggested Tags (Top 5)")
    accepted = []
    for tag, score in st.session_state["suggestions"]:
        if st.checkbox(f"{tag} — {score*100:.1f}%", value=True, key=f"chk_{tag}"):
            accepted.append(tag)

    st.subheader("2. Editor Review & Final Tags")
    extra = st.multiselect("Add another approved tag", [t for t in tag_names if t not in accepted])
    final_tags = accepted + extra
    status = st.selectbox("Review Status", ["Pending Review", "Reviewed", "Approved"])

    st.subheader("3. Export")
    export_df = pd.DataFrame([{
        "post_id": post_id,
        "title": title,
        "suggested_tags": "|".join([t for t, _ in st.session_state["suggestions"]]),
        "suggestion_scores": "|".join([f"{t}:{s:.3f}" for t, s in st.session_state["suggestions"]]),
        "final_tags": "|".join(final_tags),
        "review_status": status,
        "reviewed_at": datetime.now().isoformat(timespec="seconds")
    }])
    st.dataframe(export_df, use_container_width=True)
    st.download_button("Download CSV", export_df.to_csv(index=False), "blog_tagging_results.csv", "text/csv")