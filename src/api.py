from fastapi import FastAPI, HTTPException
import pandas as pd
import pickle
import os
from pydantic import BaseModel
from typing import List

app = FastAPI(title="Movie Recommendation API")

# Global variables to hold data in memory
MODEL_PATH = "output/best_model.pkl"
DATA_PATH = "data/processed_movies.csv"
COLD_START_PATH = "output/cold_start_recommendations.csv"

model = None
df_movies = None
cold_start_recs = None

@app.on_event("startup")
def load_assets():
    global model, df_movies, cold_start_recs
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
    
    if os.path.exists(DATA_PATH):
        df_movies = pd.read_csv(DATA_PATH)
        
    if os.path.exists(COLD_START_PATH):
        cold_start_recs = pd.read_csv(COLD_START_PATH)

class Recommendation(BaseModel):
    movie_id: int
    title: str
    estimated_rating: float

class RecResponse(BaseModel):
    user_id: int
    recommendations: List[Recommendation]

@app.get("/health")
def health_check():
    """Requirement #11: API Health Check"""
    return {"status": "ok"}

@app.get("/recommendations/{user_id}", response_model=RecResponse)
def get_recommendations(user_id: int):
    """Requirement #10: Recommendation Endpoint with Cold Start handling"""
    
    # Check if user exists in training data
    user_exists = False
    if df_movies is not None:
        user_exists = user_id in df_movies['user_id'].unique()

    # Case 1: Personalized Recommendations (SVD)
    if user_exists and model is not None:
        all_movie_ids = df_movies['movie_id'].unique()
        rated_movies = df_movies[df_movies['user_id'] == user_id]['movie_id'].tolist()
        movies_to_predict = [m for m in all_movie_ids if m not in rated_movies]
        
        predictions = [model.predict(user_id, m_id) for m_id in movies_to_predict]
        predictions.sort(key=lambda x: x.est, reverse=True)
        
        top_10 = []
        for p in predictions[:10]:
            title = df_movies[df_movies['movie_id'] == p.iid]['title'].iloc[0]
            top_10.append({
                "movie_id": int(p.iid),
                "title": str(title),
                "estimated_rating": float(round(p.est, 2))
            })
        return {"user_id": user_id, "recommendations": top_10}

    # Case 2: Cold Start (New User) - Requirement #10 & #9
    else:
        if cold_start_recs is not None:
            # Convert cold start average_rating to estimated_rating to match schema
            recs = []
            for _, row in cold_start_recs.iterrows():
                recs.append({
                    "movie_id": int(row['movie_id']),
                    "title": str(row['title']),
                    "estimated_rating": float(row['average_rating'])
                })
            return {"user_id": user_id, "recommendations": recs}
        else:
            raise HTTPException(status_code=503, detail="Model/Data not initialized")