from fastapi import FastAPI
import pandas as pd
import os
from surprise import Dataset, Reader, SVD

API_PORT = int(os.getenv("API_PORT", 8000))
DEFAULT_USER_ID = int(os.getenv("DEFAULT_USER_ID", 1))

DATA_FILE = "data/processed_movies.csv"
TOP_N = 10

app = FastAPI(title="Movie Recommendation API")

# Global objects loaded once
df = pd.read_csv(DATA_FILE)

# Prepare Surprise dataset
reader = Reader(rating_scale=(1, 5))
data = Dataset.load_from_df(df[["user_id", "movie_id", "rating"]], reader)
trainset = data.build_full_trainset()

# Train SVD once
svd_model = SVD(random_state=42)
svd_model.fit(trainset)

# Precompute movie titles
movie_titles = df[["movie_id", "title"]].drop_duplicates()

# Precompute cold-start recommendations
cold_start_df = (
    df.groupby(["movie_id", "title"])
    .agg(average_rating=("rating", "mean"))
    .reset_index()
    .sort_values(by="average_rating", ascending=False)
    .head(TOP_N)
)

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.get("/recommendations/{user_id}")
def get_recommendations(user_id: int):
    user_exists = user_id in df["user_id"].unique()

    # Cold-start fallback
    if not user_exists:
        return {
            "user_id": user_id,
            "recommendations": [
                {
                    "movie_id": int(row.movie_id),
                    "title": row.title,
                    "estimated_rating": float(row.average_rating),
                }
                for _, row in cold_start_df.iterrows()
            ],
        }

    # Movies user has already rated
    rated_movies = set(df[df["user_id"] == user_id]["movie_id"])
    all_movies = set(df["movie_id"].unique())
    unseen_movies = all_movies - rated_movies

    predictions = []
    for movie_id in unseen_movies:
        pred = svd_model.predict(user_id, movie_id)
        predictions.append((movie_id, pred.est))

    predictions.sort(key=lambda x: x[1], reverse=True)
    top_predictions = predictions[:TOP_N]

    result = pd.DataFrame(
        top_predictions, columns=["movie_id", "estimated_rating"]
    ).merge(movie_titles, on="movie_id", how="left")

    return {
        "user_id": user_id,
        "recommendations": [
            {
                "movie_id": int(row.movie_id),
                "title": row.title,
                "estimated_rating": float(row.estimated_rating),
            }
            for _, row in result.iterrows()
        ],
    }
