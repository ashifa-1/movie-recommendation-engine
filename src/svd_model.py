import pandas as pd
import os
from surprise import Dataset, Reader, SVD

# Paths
DATA_FILE = "data/processed_movies.csv"
OUTPUT_FILE = "output/svd_recommendations.csv"

USER_ID = 1
TOP_N = 10

def run_svd():
    # Load data
    df = pd.read_csv(DATA_FILE)

    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(
        df[["user_id", "movie_id", "rating"]],
        reader
    )

    trainset = data.build_full_trainset()

    # SVD model
    model = SVD(
        n_factors=100,
        n_epochs=20,
        random_state=42
    )

    model.fit(trainset)

    # Movies already rated by the user
    rated_movies = set(df[df["user_id"] == USER_ID]["movie_id"])
    all_movies = set(df["movie_id"].unique())
    unseen_movies = all_movies - rated_movies

    predictions = []
    for movie_id in unseen_movies:
        pred = model.predict(USER_ID, movie_id)
        predictions.append((movie_id, pred.est))

    # Sort by predicted rating
    predictions.sort(key=lambda x: x[1], reverse=True)
    top_predictions = predictions[:TOP_N]

    # Attach titles
    movie_titles = df[["movie_id", "title"]].drop_duplicates()

    result = pd.DataFrame(top_predictions, columns=["movie_id", "estimated_rating"])
    result = result.merge(movie_titles, on="movie_id", how="left")
    result = result[["movie_id", "title", "estimated_rating"]]

    os.makedirs("output", exist_ok=True)
    result.to_csv(OUTPUT_FILE, index=False)

    print("✅ SVD recommendations generated successfully.")
    print(f"📁 File saved at: {OUTPUT_FILE}")

if __name__ == "__main__":
    run_svd()
