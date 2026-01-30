import pandas as pd
import os

# Paths
RAW_DATA_DIR = "data/ml-100k"
OUTPUT_FILE = "data/processed_movies.csv"

def load_and_process_data():
    # Load ratings
    ratings = pd.read_csv(
        os.path.join(RAW_DATA_DIR, "u.data"),
        sep="\t",
        names=["user_id", "movie_id", "rating", "timestamp"]
    )

    # Genre columns as defined by MovieLens
    genre_cols = [
        "unknown", "Action", "Adventure", "Animation", "Children's", "Comedy",
        "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
        "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"
    ]

    # Load movie metadata
    movies = pd.read_csv(
        os.path.join(RAW_DATA_DIR, "u.item"),
        sep="|",
        encoding="latin-1",
        header=None
    )

    movies.columns = ["movie_id", "title", "release_date", "video_release_date",
                      "imdb_url"] + genre_cols

    # Convert genre flags into pipe-separated genres
    def extract_genres(row):
        return "|".join([genre for genre in genre_cols if row[genre] == 1])

    movies["genres"] = movies.apply(extract_genres, axis=1)

    movies = movies[["movie_id", "title", "genres"]]

    # Merge ratings with movie info
    merged = ratings.merge(movies, on="movie_id", how="left")

    # Keep required columns only
    final_df = merged[["user_id", "movie_id", "rating", "title", "genres"]]

    # Save processed file
    os.makedirs("data", exist_ok=True)
    final_df.to_csv(OUTPUT_FILE, index=False)

    print("✅ Data preprocessing completed successfully.")
    print(f"📁 File saved at: {OUTPUT_FILE}")

if __name__ == "__main__":
    load_and_process_data()
