import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import cosine_similarity

# ===================== LOAD DATA =====================

def load_data():
    try:
        movies = pd.read_csv('movies.csv')      # movieId, title, genres
        ratings = pd.read_csv('ratings.csv')    # userId, movieId, rating, timestamp
    except FileNotFoundError:
        print("Error: movies.csv or ratings.csv not found in current folder.")
        raise

    print(f"Movies loaded: {movies.shape}")
    print(f"Ratings loaded: {ratings.shape}")
    return movies, ratings


# ===================== POPULAR MOVIES =====================

def build_popularity_stats(movies, ratings):
    rating_stats = ratings.groupby('movieId')['rating'].agg(['mean', 'count']).reset_index()
    rating_stats.rename(columns={'mean': 'avg_rating', 'count': 'num_ratings'}, inplace=True)

    movies = movies.merge(rating_stats, on='movieId', how='left')
    movies['avg_rating'] = movies['avg_rating'].fillna(0)
    movies['num_ratings'] = movies['num_ratings'].fillna(0)
    return movies


def get_top_popular_movies(movies, top_n=10, min_votes=1):
    filtered = movies[movies['num_ratings'] >= min_votes].copy()
    if filtered.empty:
        return ["Not enough data to compute popular movies (try lowering min_votes)."]

    filtered = filtered.sort_values(
        by=['avg_rating', 'num_ratings'],
        ascending=False
    ).head(top_n)

    lines = []
    for _, row in filtered.iterrows():
        lines.append(
            f"{row['title']}  |  {row['genres']}  |  "
            f"⭐ {row['avg_rating']:.2f} ({int(row['num_ratings'])} ratings)"
        )
    return lines


# ===================== CONTENT-BASED MODEL =====================

def build_content_based_model(movies):
    movies['genres'] = movies['genres'].fillna('')

    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(movies['genres'])

    knn_model = NearestNeighbors(metric='cosine', algorithm='brute')
    knn_model.fit(tfidf_matrix)

    title_to_index = pd.Series(movies.index, index=movies['title']).drop_duplicates()

    return tfidf_matrix, knn_model, title_to_index


def recommend_content_based(title, movies, tfidf_matrix, knn_model, title_to_index, top_n=5):
    if title not in title_to_index:
        return [f"'{title}' not found in the movie list."]

    idx = title_to_index[title]
    distances, indices = knn_model.kneighbors(tfidf_matrix[idx], n_neighbors=top_n+1)
    indices = indices.flatten()[1:]

    recs = []
    for i in indices:
        recs.append(f"{movies.loc[i, 'title']}  |  {movies.loc[i, 'genres']}")
    return recs


# ===================== COLLABORATIVE FILTERING =====================

def build_collaborative_model(ratings):
    user_movie_matrix = ratings.pivot_table(
        index='userId',
        columns='movieId',
        values='rating'
    ).fillna(0)

    user_similarity = cosine_similarity(user_movie_matrix)
    user_similarity_df = pd.DataFrame(
        user_similarity,
        index=user_movie_matrix.index,
        columns=user_movie_matrix.index
    )

    return user_movie_matrix, user_similarity_df


def recommend_collaborative(user_id, movies, user_movie_matrix, user_similarity_df, top_n=5):
    if user_id not in user_movie_matrix.index:
        return [f"User {user_id} not found in ratings."]

    user_ratings = user_movie_matrix.loc[user_id]
    similar_users = user_similarity_df[user_id].sort_values(ascending=False).index[1:]

    scores = {}
    for other_user in similar_users:
        sim = user_similarity_df.loc[user_id, other_user]
        if sim <= 0:
            continue

        other_ratings = user_movie_matrix.loc[other_user]
        unrated_by_user = (user_ratings == 0) & (other_ratings > 0)

        for movie_id, rating in other_ratings[unrated_by_user].items():
            scores[movie_id] = scores.get(movie_id, 0) + sim * rating

    if not scores:
        return [f"No recommendations could be computed for user {user_id}."]

    sorted_movies = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]

    recs = []
    for movie_id, score in sorted_movies:
        row = movies[movies['movieId'] == movie_id]
        if not row.empty:
            title = row['title'].values[0]
            genres = row['genres'].values[0]
            recs.append(f"{title}  |  {genres}  |  score: {score:.2f}")
    if not recs:
        return [f"No recommendations could be computed for user {user_id}."]
    return recs


# ===================== MAIN CLI =====================

def main():
    movies, ratings = load_data()

    # prepare all models
    movies = build_popularity_stats(movies, ratings)
    tfidf_matrix, knn_model, title_to_index = build_content_based_model(movies)
    user_movie_matrix, user_similarity_df = build_collaborative_model(ratings)

    while True:
        print("\n==============================")
        print(" Movie Recommendation System")
        print("==============================")
        print("1. Recommend by movie title (content-based)")
        print("2. Recommend by user ID (collaborative)")
        print("3. Show top popular movies")
        print("4. Exit")

        choice = input("Choose an option (1/2/3/4): ").strip()

        if choice == "1":
            title = input("\nEnter movie title (exact or copy from dataset): ").strip()
            recs = recommend_content_based(title, movies, tfidf_matrix, knn_model, title_to_index, top_n=5)
            print(f"\nContent-based recommendations for: {title}\n")
            for r in recs:
                print("-", r)

        elif choice == "2":
            user_str = input("\nEnter user ID (e.g., 1, 10, 50): ").strip()
            try:
                user_id = int(user_str)
            except ValueError:
                print("User ID must be an integer.")
                continue

            recs = recommend_collaborative(user_id, movies, user_movie_matrix, user_similarity_df, top_n=5)
            print(f"\nCollaborative recommendations for user: {user_id}\n")
            for r in recs:
                print("-", r)

        elif choice == "3":
            try:
                top_n = int(input("How many movies do you want to see? (default 10): ") or "10")
            except ValueError:
                top_n = 10
            try:
                min_votes = int(input("Minimum number of ratings? (default 1): ") or "1")
            except ValueError:
                min_votes = 1

            recs = get_top_popular_movies(movies, top_n=top_n, min_votes=min_votes)
            print("\nTop popular movies:\n")
            for r in recs:
                print("-", r)

        elif choice == "4":
            print("Goodbye!")
            break
        else:
            print("Invalid choice. Please choose 1, 2, 3, or 4.")


if __name__ == "__main__":
    main()
