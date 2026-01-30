import pandas as pd
import json
import os
import numpy as np
from surprise import Dataset, Reader, KNNBasic, SVD
from surprise.model_selection import train_test_split
from surprise import accuracy

DATA_FILE = "data/processed_movies.csv"
OUTPUT_FILE = "output/evaluation_metrics.json"

TOP_K = 10
RELEVANT_THRESHOLD = 4.0

def precision_at_k(predictions, k=10, threshold=4.0):
    user_est_true = {}
    for uid, iid, true_r, est, _ in predictions:
        user_est_true.setdefault(uid, []).append((est, true_r))

    precisions = []
    for uid, user_ratings in user_est_true.items():
        user_ratings.sort(key=lambda x: x[0], reverse=True)
        top_k = user_ratings[:k]
        relevant = sum((true_r >= threshold) for _, true_r in top_k)
        precisions.append(relevant / k)

    return np.mean(precisions)

def ndcg_at_k(predictions, k=10):
    user_est_true = {}
    for uid, iid, true_r, est, _ in predictions:
        user_est_true.setdefault(uid, []).append((est, true_r))

    ndcgs = []
    for uid, user_ratings in user_est_true.items():
        user_ratings.sort(key=lambda x: x[0], reverse=True)
        dcg = 0.0
        idcg = 0.0

        for i, (_, true_r) in enumerate(user_ratings[:k]):
            dcg += (2 ** true_r - 1) / np.log2(i + 2)

        ideal_ratings = sorted(user_ratings, key=lambda x: x[1], reverse=True)
        for i, (_, true_r) in enumerate(ideal_ratings[:k]):
            idcg += (2 ** true_r - 1) / np.log2(i + 2)

        if idcg > 0:
            ndcgs.append(dcg / idcg)

    return np.mean(ndcgs)

def evaluate():
    df = pd.read_csv(DATA_FILE)
    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(df[["user_id", "movie_id", "rating"]], reader)

    trainset, testset = train_test_split(data, test_size=0.25, random_state=42)

    results = {}

    # User-based CF
    knn = KNNBasic(sim_options={"name": "cosine", "user_based": True})
    knn.fit(trainset)
    knn_preds = knn.test(testset)

    results["user_based_cf"] = {
        "rmse": accuracy.rmse(knn_preds, verbose=False),
        "precision_at_10": precision_at_k(knn_preds, TOP_K, RELEVANT_THRESHOLD),
        "ndcg_at_10": ndcg_at_k(knn_preds, TOP_K)
    }

    # SVD
    svd = SVD(random_state=42)
    svd.fit(trainset)
    svd_preds = svd.test(testset)

    results["svd"] = {
        "rmse": accuracy.rmse(svd_preds, verbose=False),
        "precision_at_10": precision_at_k(svd_preds, TOP_K, RELEVANT_THRESHOLD),
        "ndcg_at_10": ndcg_at_k(svd_preds, TOP_K)
    }

    os.makedirs("output", exist_ok=True)
    with open(OUTPUT_FILE, "w") as f:
        json.dump(results, f, indent=2)

    print("✅ Model evaluation completed successfully.")
    print(f"📁 Metrics saved at: {OUTPUT_FILE}")

if __name__ == "__main__":
    evaluate()
