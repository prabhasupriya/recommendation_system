import os
import pandas as pd
import pickle
from surprise import Reader, Dataset, SVD # Added these to fix your errors

from data_preprocessing import download_and_prepare_data
from models import train_svd, train_knn_user, train_knn_item, get_content_recs, get_cold_start_recs
from evaluation import run_evaluation

def save_top_10(algo, df, user_id, filename, score_col_name="estimated_rating"):
    """Helper to generate top 10 for requirements #5 and #6"""
    all_movie_ids = df['movie_id'].unique()
    rated_movies = df[df['user_id'] == user_id]['movie_id'].tolist()
    to_predict = [m for m in all_movie_ids if m not in rated_movies]
    
    predictions = [algo.predict(user_id, m_id) for m_id in to_predict]
    predictions.sort(key=lambda x: x.est, reverse=True)
    
    top_10 = []
    for p in predictions[:10]:
        title = df[df['movie_id'] == p.iid]['title'].iloc[0]
        top_10.append({
            "movie_id": int(p.iid),
            "title": title,
            score_col_name: p.est
        })
    pd.DataFrame(top_10).to_csv(f"output/{filename}", index=False)

def main():
    # Setup
    os.makedirs('output', exist_ok=True)
    os.makedirs('data', exist_ok=True)

    # 1. Preprocessing (Req #4)
    print("Processing data...")
    df = download_and_prepare_data()

    # Create Surprise Dataset
    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(df[['user_id', 'movie_id', 'rating']], reader)
    full_trainset = data.build_full_trainset()

    # 2. Collaborative Filtering (Req #5 & #6)
    print("Training CF models...")
    svd_algo = train_svd(full_trainset)
    save_top_10(svd_algo, df, 1, "svd_recommendations.csv")
    
    knn_user_algo = train_knn_user(full_trainset)
    save_top_10(knn_user_algo, df, 1, "user_based_recommendations.csv")

    # 3. Content-Based (Req #7)
    print("Generating Content-based recommendations...")
    content_recs = get_content_recs(df, user_id=1)
    content_recs.to_csv('output/content_based_recommendations.csv', index=False)

    # 4. Cold Start (Req #9)
    print("Generating Cold Start data...")
    cold_start = get_cold_start_recs(df)
    cold_start.to_csv('output/cold_start_recommendations.csv', index=False)

    # 5. Evaluation (Req #8)
    print("Running evaluation...")
    run_evaluation(df)

    # 6. Save final SVD for API (Req #10)
    with open('output/best_model.pkl', 'wb') as f:
        pickle.dump(svd_algo, f)
    print("All tasks complete. API is ready to start.")

if __name__ == "__main__":
    main()