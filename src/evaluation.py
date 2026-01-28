import pandas as pd
import numpy as np
import json
from surprise import Dataset, Reader, accuracy
from surprise.model_selection import train_test_split
from collections import defaultdict

def precision_recall_at_k(predictions, k=10, threshold=3.5):
    """Return precision and recall at k metrics for each user."""
    user_est_true = defaultdict(list)
    for uid, _, true_r, est, _ in predictions:
        user_est_true[uid].append((est, true_r))

    precisions = dict()
    for uid, user_ratings in user_est_true.items():
        # Sort user ratings by estimated value
        user_ratings.sort(key=lambda x: x[0], reverse=True)
        # Number of relevant items
        n_rel = sum((true_r >= threshold) for (_, true_r) in user_ratings)
        # Number of recommended items in top k
        n_rec_k = sum((est >= threshold) for (est, _) in user_ratings[:k])
        # Precision@K: Proportion of recommended items that are relevant
        precisions[uid] = n_rec_k / k if k != 0 else 0

    return np.mean(list(precisions.values()))

def ndcg_at_k(predictions, k=10):
    """Calculate Normalized Discounted Cumulative Gain at k."""
    user_ratings = defaultdict(list)
    for uid, _, true_r, est, _ in predictions:
        user_ratings[uid].append((est, true_r))
    
    ndcgs = []
    for uid, ratings in user_ratings.items():
        ratings.sort(key=lambda x: x[0], reverse=True)
        top_k_ratings = [r for (_, r) in ratings[:k]]
        
        # DCG calculation
        dcg = sum([r / np.log2(i + 2) for i, r in enumerate(top_k_ratings)])
        
        # IDCG calculation (Ideal DCG)
        ideal_ratings = sorted([r for (_, r) in ratings], reverse=True)[:k]
        idcg = sum([r / np.log2(i + 2) for i, r in enumerate(ideal_ratings)])
        
        if idcg > 0:
            ndcgs.append(dcg / idcg)
            
    return np.mean(ndcgs) if ndcgs else 0

def run_evaluation(df):
    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(df[['user_id', 'movie_id', 'rating']], reader)
    trainset, testset = train_test_split(data, test_size=0.2, random_state=42)

    from src.models import train_svd, train_knn_user # Assuming these exist in models.py
    
    results = {}
    
    # Evaluate SVD
    algo_svd = train_svd(trainset) # Pass trainset directly
    preds_svd = algo_svd.test(testset)
    results['svd'] = {
        "rmse": float(accuracy.rmse(preds_svd, verbose=False)),
        "precision_at_10": float(precision_recall_at_k(preds_svd, k=10)),
        "ndcg_at_10": float(ndcg_at_k(preds_svd, k=10))
    }

    # Evaluate User-Based CF
    algo_user = train_knn_user(trainset)
    preds_user = algo_user.test(testset)
    results['user_based_cf'] = {
        "rmse": float(accuracy.rmse(preds_user, verbose=False)),
        "precision_at_10": float(precision_recall_at_k(preds_user, k=10)),
        "ndcg_at_10": float(ndcg_at_k(preds_user, k=10))
    }

    with open('output/evaluation_metrics.json', 'w') as f:
        json.dump(results, f, indent=4)
    
    return results