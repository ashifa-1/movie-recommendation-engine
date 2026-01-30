# Movie Recommendation Engine with Surprise and Scikit-learn

## Overview

This project implements a comprehensive Movie Recommendation Engine using the MovieLens 100k dataset. It demonstrates multiple recommendation techniques used in real-world systems such as Netflix and Amazon, including:
- User-Based Collaborative Filtering
- Item-Based Collaborative Filtering
- Matrix Factorization using SVD
- Content-Based Filtering using movie genres

The system also handles the cold-start problem, evaluates model performance using industry-standard metrics, and exposes recommendations through a FastAPI-based REST API.

The entire application is containerized using Docker and orchestrated with Docker Compose for reproducibility and one-command execution.

## Features

- Data preprocessing and merging of MovieLens datasets
- Multiple recommendation algorithms
- Model evaluation using RMSE, Precision@10, and NDCG@10
- Cold-start recommendations for new users
- REST API for fetching recommendations
- Dockerized end-to-end pipeline
- One-command startup using docker-compose

## Project Structure
```
movie-recommendation-engine/
│
├── data/
│   └── ml-100k/                 # Raw MovieLens dataset
│
├── src/
│   ├── data_preprocessing.py    # Data cleaning and merging
│   ├── user_based_cf.py         # User-based collaborative filtering
│   ├── svd_model.py             # Matrix factorization using SVD
│   ├── content_based.py         # Content-based filtering using genres
│   ├── evaluate_models.py       # Model evaluation metrics
│   ├── cold_start.py            # Cold-start recommendations
│   └── api.py                   # FastAPI application
│
├── output/                      # Generated outputs (created at runtime)
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

> Note: The output/ directory is intentionally generated at runtime.

## Dataset

MovieLens 100k Dataset

Contains 100,000 ratings from 943 users on 1,682 movies

### Files used:

- u.data (ratings)
- u.item (movie metadata)

## Recommendation Models
### 1. User-Based Collaborative Filtering
- Uses k-Nearest Neighbors
- Recommends movies based on similar users

### 2. Matrix Factorization (SVD)

- Uses the Surprise library
- Learns latent user and item features
- Selected as the primary model for the API due to performance and accuracy

### 3. Content-Based Filtering

- Uses movie genres
- Applies TF-IDF vectorization
- Computes cosine similarity between movies

## Model Evaluation

#### Models are evaluated using:

**RMSE**: Measures rating prediction accuracy

**Precision@10**: Measures relevance of top-10 recommendations

**NDCG@10**: Measures ranking quality

## Evaluation results are saved to:

- output/evaluation_metrics.json

#### Cold-Start Handling

For users with no prior interaction history, the system recommends the most popular movies based on highest average ratings across all users.

Output:

``` output/cold_start_recommendations.csv ```

#### API Endpoints

The API is built using FastAPI and runs inside Docker.

**Health Check**
- GET /health


**Response:**
```
{
  "status": "ok"
}
```

**Get Recommendations**
```
GET /recommendations/{user_id}
```

- Returns top 10 movie recommendations
- Uses SVD for existing users
- Falls back to cold-start recommendations for new users

**Response:**
```
{
  "user_id": 1,
  "recommendations": [
    {
      "movie_id": 123,
      "title": "Movie Title",
      "estimated_rating": 4.8
    }
  ]
}
```
## Environment Variables

- Documented in .env.example:
```
API_PORT=8000
DEFAULT_USER_ID=1
```

>Create a local .env file with these values before running Docker.

## How to Run the Project
### Prerequisites

- Docker
- Docker Compose

Run with Docker (One Command)

```docker-compose up --build```

-> After startup, the API will be available at:

```http://localhost:8000```

### Outputs Generated at Runtime

When the application runs, the following files are generated automatically:

- data/processed_movies.csv
- output/user_based_recommendations.csv
- output/svd_recommendations.csv
- output/content_based_recommendations.csv
- output/evaluation_metrics.json
- output/cold_start_recommendations.csv

### Technologies Used

- Python
- Pandas, NumPy
- Scikit-learn
- Surprise
- FastAPI
- Docker & Docker Compose

## Conclusion

This project demonstrates a complete, production-style recommendation system, covering data preprocessing, multiple modeling approaches, evaluation, API deployment, and containerization. It follows best practices for reproducibility, modularity, and scalability.