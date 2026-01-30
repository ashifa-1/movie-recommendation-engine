import pandas as pd
import os
from surprise import Dataset, Reader, KNNBasic

# Paths
DATA_FILE = "data/processed_movies.csv"
OUTPUT_FILE = "output/user_based_recommendations.csv"

USER_ID = 1
TOP_N = 10

def run_user_based_cf():
    # Load processed data
    df = pd.read_csv(DATA_FILE)

    # Surprise needs only user, item, rating
    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(
        df[["user_id", "movie_id", "rating"]],
        reader
    )

    trainset = data.build_full_trainset()

    # User-based KNN configuration
    sim_options = {
        "name": "cosine",
        "user_based": True
    }

    model = KNNBasic(sim_options=sim_options)
    model.fit(trainset)

    # Movies already rated by the user
    rated_movies = set(df[df["user_id"] == USER_ID]["movie_id"])

    # All movie IDs
    all_movies = set(df["movie_id"].unique())

    # Movies not yet rated
    unseen_movies = all_movies - rated_movies

    predictions = []

    for movie_id in unseen_movies:
        pred = model.predict(USER_ID, movie_id)
        predictions.append((movie_id, pred.est))

    # Sort by estimated rating
    predictions.sort(key=lambda x: x[1], reverse=True)

    top_predictions = predictions[:TOP_N]

    # Attach movie titles
    movie_titles = df[["movie_id", "title"]].drop_duplicates()

    result = pd.DataFrame(top_predictions, columns=["movie_id", "estimated_rating"])
    result = result.merge(movie_titles, on="movie_id", how="left")

    result = result[["movie_id", "title", "estimated_rating"]]

    # Ensure output directory exists
    os.makedirs("output", exist_ok=True)

    result.to_csv(OUTPUT_FILE, index=False)

    print("✅ User-Based CF recommendations generated successfully.")
    print(f"📁 File saved at: {OUTPUT_FILE}")

if __name__ == "__main__":
    run_user_based_cf()
