"""Streamlit web app. Run with: streamlit run app.py"""
import streamlit as st

from recommender import BookRecommender

st.set_page_config(page_title="Book Recommender", page_icon="📚")
st.title("📚 Book Recommendation System")


@st.cache_resource
def load_model():
    return BookRecommender("books.csv")


rec = load_model()
mode = st.radio("Recommend based on:", ["A book I liked", "A description"], horizontal=True)
n = st.slider("Number of recommendations", 3, 10, 5)

if mode == "A book I liked":
    title = st.selectbox("Pick a book", sorted(rec.titles))
    if st.button("Recommend"):
        matched, results = rec.recommend_by_book(title, n)
        st.subheader(f"Because you liked {matched}")
        st.dataframe(results, use_container_width=True, hide_index=True)
else:
    query = st.text_input("Describe what you want to read", "a thrilling detective story")
    if st.button("Recommend"):
        st.dataframe(rec.recommend_by_text(query, n), use_container_width=True, hide_index=True)
