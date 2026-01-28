import pandas as pd
from surprise import SVD, KNNBasic, Reader, Dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def train_svd(trainset):
    """Requirement #6: Matrix Factorization SVD"""
    algo = SVD(random_state=42)
    algo.fit(trainset)
    return algo

def train_knn_user(trainset):
    """Requirement #5: User-Based CF"""
    sim_options = {'name': 'cosine', 'user_based': True}
    algo = KNNBasic(sim_options=sim_options, verbose=False)
    algo.fit(trainset)
    return algo

def train_knn_item(trainset):
    """Item-Based CF (Modular design)"""
    sim_options = {'name': 'cosine', 'user_based': False}
    algo = KNNBasic(sim_options=sim_options, verbose=False)
    algo.fit(trainset)
    return algo

def get_cold_start_recs(df, n=10):
    """Requirement #9: Cold-start based on popular movies"""
    movie_stats = df.groupby(['movie_id', 'title'])['rating'].agg(['count', 'mean']).reset_index()
    # Filter for movies with at least 50 ratings for quality
    popular = movie_stats[movie_stats['count'] > 50].sort_values(by='mean', ascending=False).head(n)
    popular.columns = ['movie_id', 'title', 'count', 'average_rating']
    return popular[['movie_id', 'title', 'average_rating']]

def get_content_recs(df, user_id=1, n=10):
    """Requirement #7: Content-Based Filtering using Genres"""
    # Create unique movie list
    movies = df[['movie_id', 'title', 'genres']].drop_duplicates()
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(movies['genres'])
    
    # Calculate similarity
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    
    # Find movies the user has liked (rating >= 4)
    user_liked = df[(df['user_id'] == user_id) & (df['rating'] >= 4)]
    if user_liked.empty:
        user_liked = df[df['user_id'] == user_id].sort_values(by='rating', ascending=False)
    
    # Simple content logic: find movies similar to their top rated movie
    top_movie_id = user_liked.iloc[0]['movie_id']
    idx = movies[movies['movie_id'] == top_movie_id].index[0]
    
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:n+1]
    
    movie_indices = [i[0] for i in sim_scores]
    recs = movies.iloc[movie_indices].copy()
    recs['similarity_score'] = [i[1] for i in sim_scores]
    return recs[['movie_id', 'title', 'similarity_score']]