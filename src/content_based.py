import pandas as pd
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_FILE = "data/processed_movies.csv"
OUTPUT_FILE = "output/content_based_recommendations.csv"

USER_ID = 1
TOP_N = 10

def run_content_based():
    df = pd.read_csv(DATA_FILE)

    # Movie-level dataframe with reset index
    movies = df[["movie_id", "title", "genres"]].drop_duplicates().reset_index(drop=True)

    # Map movie_id -> row index
    movie_id_to_idx = pd.Series(movies.index, index=movies["movie_id"])

    # TF-IDF on genres
    tfidf = TfidfVectorizer(tokenizer=lambda x: x.split("|"))
    tfidf_matrix = tfidf.fit_transform(movies["genres"])

    # Cosine similarity
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

    # Movies user liked
    liked_movie_ids = df[
        (df["user_id"] == USER_ID) & (df["rating"] >= 4)
    ]["movie_id"].unique()

    if len(liked_movie_ids) == 0:
        raise ValueError("User has no liked movies for content-based filtering.")

    # Accumulate similarity scores
    similarity_scores = pd.Series(0.0, index=movies.index)

    for movie_id in liked_movie_ids:
        idx = movie_id_to_idx[movie_id]
        similarity_scores += cosine_sim[idx]

    # Remove already rated movies
    rated_movie_ids = set(df[df["user_id"] == USER_ID]["movie_id"])

    rated_indices = [
        movie_id_to_idx[movie_id]
        for movie_id in rated_movie_ids
        if movie_id in movie_id_to_idx
    ]

    similarity_scores.drop(index=rated_indices, inplace=True)

    # Top recommendations
    top_indices = similarity_scores.sort_values(ascending=False).head(TOP_N).index

    result = movies.loc[top_indices].copy()
    result["similarity_score"] = similarity_scores.loc[top_indices].values

    result = result[["movie_id", "title", "similarity_score"]]

    os.makedirs("output", exist_ok=True)
    result.to_csv(OUTPUT_FILE, index=False)

    print("✅ Content-based recommendations generated successfully.")
    print(f"📁 File saved at: {OUTPUT_FILE}")

if __name__ == "__main__":
    run_content_based()
