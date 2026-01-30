import pandas as pd
import os

DATA_FILE = "data/processed_movies.csv"
OUTPUT_FILE = "output/cold_start_recommendations.csv"
TOP_N = 10

def generate_cold_start():
    df = pd.read_csv(DATA_FILE)

    # Compute average rating per movie
    movie_stats = (
        df.groupby(["movie_id", "title"])
        .agg(average_rating=("rating", "mean"))
        .reset_index()
    )

    # Sort by average rating (descending)
    top_movies = movie_stats.sort_values(
        by="average_rating", ascending=False
    ).head(TOP_N)

    os.makedirs("output", exist_ok=True)
    top_movies.to_csv(OUTPUT_FILE, index=False)

    print("✅ Cold-start recommendations generated successfully.")
    print(f"📁 File saved at: {OUTPUT_FILE}")

if __name__ == "__main__":
    generate_cold_start()
