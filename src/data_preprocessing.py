import pandas as pd
import os
import requests
import zipfile

def download_and_prepare_data():
    data_dir = 'data'
    zip_path = os.path.join(data_dir, 'ml-100k.zip')
    url = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
    
    # 1. Download if not exists
    if not os.path.exists(os.path.join(data_dir, 'ml-100k')):
        print("Downloading MovieLens 100k...")
        r = requests.get(url)
        with open(zip_path, 'wb') as f:
            f.write(r.content)
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(data_dir)

    # 2. Load Raw Files
    # u.data: user_id | item_id | rating | timestamp
    ratings = pd.read_csv(f'{data_dir}/ml-100k/u.data', sep='\t', names=['user_id', 'movie_id', 'rating', 'timestamp'])
    
    # u.item: movie_id | title | release_date | ... | genres
    cols = "movie_id | title | release_date | video_release_date | IMDb_URL | unknown | Action | Adventure | Animation | Children | Comedy | Crime | Documentary | Drama | Fantasy | Film-Noir | Horror | Musical | Mystery | Romance | Sci-Fi | Thriller | War | Western"
    column_names = [c.strip() for c in cols.split('|')]
    items = pd.read_csv(f'{data_dir}/ml-100k/u.item', sep='|', names=column_names, encoding='latin-1')

    # 3. Process Genres (Convert binary columns back to pipe-separated string)
    genre_cols = column_names[5:]
    def get_genres(row):
        return "|".join([g for g in genre_cols if row[g] == 1])
    
    items['genres'] = items.apply(get_genres, axis=1)
    
    # 4. Merge and Save (Requirement #4)
    df = pd.merge(ratings, items[['movie_id', 'title', 'genres']], on='movie_id')
    df = df[['user_id', 'movie_id', 'rating', 'title', 'genres']]
    df.to_csv('data/processed_movies.csv', index=False)
    print("Data processed and saved to data/processed_movies.csv")
    return df

if __name__ == "__main__":
    download_and_prepare_data()