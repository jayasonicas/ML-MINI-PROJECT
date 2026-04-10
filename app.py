import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(page_title="Book Recommendation System", layout="wide")

st.title("📚 Intelligent Book Recommendation System")


# -----------------------------
# Load Dataset (Cached)
# -----------------------------
@st.cache_data
def load_data():

    books = pd.read_csv(
        "Books.csv",
        sep=";",
        encoding="latin-1",
        on_bad_lines="skip",
        low_memory=False
    )

    ratings = pd.read_csv(
        "Ratings.csv",
        sep=";",
        encoding="latin-1"
    )

    users = pd.read_csv(
        "Users.csv",
        sep=";",
        encoding="latin-1"
    )

    return books, ratings, users


books, ratings, users = load_data()

st.success("✅ Dataset Loaded Successfully")


# -----------------------------
# Clean Dataset
# -----------------------------
books = books[[
    "ISBN",
    "Book-Title",
    "Book-Author",
    "Year-Of-Publication",
    "Publisher"
]]

ratings["Book-Rating"] = pd.to_numeric(
    ratings["Book-Rating"],
    errors="coerce"
)

ratings.dropna(inplace=True)


# -----------------------------
# Merge Dataset
# -----------------------------
ratings_with_books = ratings.merge(books, on="ISBN")


# -----------------------------
# Smart Filtering (FAST VERSION)
# -----------------------------
popular_books = ratings_with_books.groupby(
    "Book-Title"
)["Book-Rating"].count() >= 25

popular_books = popular_books[popular_books].index

final_ratings = ratings_with_books[
    ratings_with_books["Book-Title"].isin(popular_books)
]


# Reduce dataset size for speed
final_ratings = final_ratings.head(3000)


# -----------------------------
# Pivot Table + Similarity (Cached)
# -----------------------------
@st.cache_data
def compute_similarity(data):

    pivot_table = data.pivot_table(
        index="Book-Title",
        columns="User-ID",
        values="Book-Rating"
    ).fillna(0)

    similarity_matrix = cosine_similarity(pivot_table)

    return pivot_table, similarity_matrix


pivot_table, similarity_matrix = compute_similarity(final_ratings)


# Safety check
if pivot_table.shape[0] < 5:

    st.error("Dataset too small after filtering.")

    st.stop()


# -----------------------------
# Sidebar Inputs
# -----------------------------
st.sidebar.header("📌 Enter Your Preferences")

user_age = st.sidebar.slider(
    "Select Your Age",
    10,
    80,
    20
)


# Faster dropdown lists
top_authors = books["Book-Author"].value_counts().head(200).index

selected_author = st.sidebar.selectbox(
    "Choose Favorite Author",
    top_authors
)


top_publishers = books["Publisher"].value_counts().head(200).index

selected_publisher = st.sidebar.selectbox(
    "Choose Publisher",
    top_publishers
)


selected_book = st.sidebar.selectbox(
    "Choose a Book You Like",
    pivot_table.index
)


# -----------------------------
# Recommendation Function
# -----------------------------
def recommend_books(book_name):

    index = np.where(
        pivot_table.index == book_name
    )[0][0]

    similar_books = sorted(
        list(enumerate(similarity_matrix[index])),
        key=lambda x: x[1],
        reverse=True
    )[1:6]

    return [
        pivot_table.index[i[0]]
        for i in similar_books
    ]


# -----------------------------
# Recommend Button
# -----------------------------
if st.button("🔍 Recommend Books"):

    recommendations = recommend_books(
        selected_book
    )

    st.subheader("📖 Recommended Books For You")

    for book in recommendations:

        st.write("👉", book)


# -----------------------------
# Age-Based Recommendation
# -----------------------------
st.subheader("🎯 Age-Based Suggestions")

if user_age < 18:

    st.write("📘 Young Readers / Fantasy")

elif user_age < 30:

    st.write("📗 Fiction / Adventure")

elif user_age < 50:

    st.write("📙 Biography / Thriller")

else:

    st.write("📕 Spiritual / Historical")


# -----------------------------
# Author-Based Suggestions
# -----------------------------
st.subheader("✍️ Author-Based Suggestions")

author_books = books[
    books["Book-Author"] == selected_author
]

st.write(author_books["Book-Title"].head(5))


# -----------------------------
# Publisher-Based Suggestions
# -----------------------------
st.subheader("🏢 Publisher-Based Suggestions")

publisher_books = books[
    books["Publisher"] == selected_publisher
]

st.write(publisher_books["Book-Title"].head(5))


st.success("✅ Recommendation Completed Successfully!")