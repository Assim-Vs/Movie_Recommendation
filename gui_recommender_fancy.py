import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# ===================== DATA & MODELS =====================

def load_data():
    try:
        movies = pd.read_csv('movies.csv')      # movieId, title, genres
        ratings = pd.read_csv('ratings.csv')    # userId, movieId, rating, timestamp
    except FileNotFoundError:
        messagebox.showerror("Error", "movies.csv or ratings.csv not found in current folder.")
        raise

    print(f"Movies loaded: {movies.shape}")
    print(f"Ratings loaded: {ratings.shape}")
    return movies, ratings


def build_popularity_stats(movies, ratings):
    rating_stats = ratings.groupby('movieId')['rating'].agg(['mean', 'count']).reset_index()
    rating_stats.rename(columns={'mean': 'avg_rating', 'count': 'num_ratings'}, inplace=True)

    movies = movies.merge(rating_stats, on='movieId', how='left')
    movies['avg_rating'] = movies['avg_rating'].fillna(0)
    movies['num_ratings'] = movies['num_ratings'].fillna(0)
    return movies


def get_top_popular_movies(movies, top_n=10, min_votes=2):
    filtered = movies[movies['num_ratings'] >= min_votes].copy()
    if filtered.empty:
        return ["Not enough data to compute popular movies (try lowering min_votes)."]

    filtered['score'] = filtered['avg_rating'] * np.log1p(filtered['num_ratings'])
    filtered = filtered.sort_values(by=['score'], ascending=False).head(top_n)

    lines = []
    for _, row in filtered.iterrows():
        lines.append(
            f"{row['title']}  |  {row['genres']}  |  "
            f"⭐ {row['avg_rating']:.2f} ({int(row['num_ratings'])} ratings)"
        )
    return lines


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
        return [f"User {user_id} not found in ratings. Try 1, 2, or 3."]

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


# ===================== GUI APP =====================

class MovieRecommenderApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Movie Recommendation System")
        self.root.geometry("900x600")
        self.root.minsize(850, 550)

        # Background canvas
        self.bg_canvas = tk.Canvas(self.root, highlightthickness=0, bd=0)
        self.bg_canvas.pack(fill="both", expand=True)
        self.bg_canvas.bind("<Configure>", self.on_resize)

        # Main frame on top of canvas
        self.main_frame = tk.Frame(self.root, bg="#000000")
        self.main_frame.place(relx=0.5, rely=0.5, anchor="center", relwidth=0.96, relheight=0.96)

        self.setup_styles()
        self.create_widgets()

        # Load data and models
        self.movies, self.ratings = load_data()
        self.movies = build_popularity_stats(self.movies, self.ratings)
        self.tfidf_matrix, self.knn_model, self.title_to_index = build_content_based_model(self.movies)
        self.user_movie_matrix, self.user_similarity_df = build_collaborative_model(self.ratings)

        # Typing animation
        self.animation_text = ""
        self.animation_index = 0

    # ----- Background gradient -----
    def draw_gradient(self, width, height):
        self.bg_canvas.delete("gradient")
        start_color = (40, 0, 80)
        end_color = (5, 5, 40)
        steps = 50
        r1, g1, b1 = start_color
        r2, g2, b2 = end_color

        for i in range(steps):
            r = int(r1 + (r2 - r1) * (i / steps))
            g = int(g1 + (g2 - g1) * (i / steps))
            b = int(b1 + (b2 - b1) * (i / steps))
            color = f"#{r:02x}{g:02x}{b:02x}"
            y1 = int(i * height / steps)
            y2 = int((i + 1) * height / steps)
            self.bg_canvas.create_rectangle(0, y1, width, y2, outline="", fill=color, tags="gradient")

    def on_resize(self, event):
        self.draw_gradient(event.width, event.height)

    # ----- Styles -----
    def setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")

        style.configure("Title.TLabel",
                        font=("Segoe UI", 20, "bold"),
                        foreground="white",
                        background="#000000")

        style.configure("Subtitle.TLabel",
                        font=("Segoe UI", 10),
                        foreground="#d0d0ff",
                        background="#000000")

        style.configure("Card.TFrame",
                        background="#101020",
                        relief="ridge",
                        borderwidth=1)

        style.configure("TLabel",
                        font=("Segoe UI", 10),
                        foreground="white",
                        background="#101020")

        style.configure("TButton",
                        font=("Segoe UI", 10, "bold"),
                        padding=6)

        style.map("TButton",
                  foreground=[("!disabled", "white")],
                  background=[("!disabled", "#4b6fff"), ("pressed", "#3245b5")])

        style.configure("TCombobox",
                        font=("Segoe UI", 10))

        style.configure("Result.TLabel",
                        font=("Consolas", 10),
                        background="#101020",
                        foreground="#e0e0ff")

    # ----- Widgets -----
    def create_widgets(self):
        self.main_frame.columnconfigure(0, weight=1)
        self.main_frame.rowconfigure(3, weight=1)

        title_label = ttk.Label(
            self.main_frame,
            text="🎬 Movie Recommendation System",
            style="Title.TLabel"
        )
        title_label.grid(row=0, column=0, pady=(20, 5), padx=20, sticky="n")

        subtitle_label = ttk.Label(
            self.main_frame,
            text="Content-based • Collaborative • Popular Movies",
            style="Subtitle.TLabel"
        )
        subtitle_label.grid(row=1, column=0, pady=(0, 15), padx=20, sticky="n")

        # Card container
        card = ttk.Frame(self.main_frame, style="Card.TFrame")
        card.grid(row=2, column=0, padx=40, pady=10, sticky="nsew")
        card.columnconfigure(1, weight=1)

        ttk.Label(card, text="Choose Mode:").grid(row=0, column=0, padx=15, pady=(15, 5), sticky="w")

        self.mode_var = tk.StringVar()
        self.mode_combo = ttk.Combobox(
            card,
            textvariable=self.mode_var,
            state="readonly",
            values=[
                "Recommend by movie title (content-based)",
                "Recommend by user ID (collaborative)",
                "Show top popular movies"
            ]
        )
        self.mode_combo.grid(row=0, column=1, padx=15, pady=(15, 5), sticky="ew")
        self.mode_combo.current(0)
        self.mode_combo.bind("<<ComboboxSelected>>", self.on_mode_change)

        self.input_label = ttk.Label(card, text="Movie Title:")
        self.input_label.grid(row=1, column=0, padx=15, pady=5, sticky="w")

        self.input_entry = ttk.Entry(card)
        self.input_entry.grid(row=1, column=1, padx=15, pady=5, sticky="ew")

        self.recommend_button = ttk.Button(card, text="Get Recommendations", command=self.on_recommend)
        self.recommend_button.grid(row=2, column=0, columnspan=2, padx=15, pady=(10, 15), sticky="ew")

        self.tip_label = ttk.Label(
            card,
            text="Tip: For collaborative mode, try user IDs 1, 2, or 3.",
            style="Subtitle.TLabel"
        )
        self.tip_label.grid(row=3, column=0, columnspan=2, padx=15, pady=(0, 10), sticky="w")

        # Results area
        result_frame = ttk.Frame(self.main_frame, style="Card.TFrame")
        result_frame.grid(row=3, column=0, padx=40, pady=(5, 20), sticky="nsew")
        result_frame.rowconfigure(1, weight=1)
        result_frame.columnconfigure(0, weight=1)

        result_title = ttk.Label(result_frame, text="Recommendations:", style="TLabel")
        result_title.grid(row=0, column=0, padx=15, pady=(10, 0), sticky="w")

        self.result_text = tk.Text(
            result_frame,
            height=15,
            wrap="word",
            bg="#101020",
            fg="#e0e0ff",
            insertbackground="white",
            relief="flat",
            font=("Consolas", 10)
        )
        self.result_text.grid(row=1, column=0, padx=15, pady=10, sticky="nsew")

        scrollbar = ttk.Scrollbar(result_frame, command=self.result_text.yview)
        scrollbar.grid(row=1, column=1, sticky="ns", pady=10)
        self.result_text.config(yscrollcommand=scrollbar.set)

        # Default placeholder
        self.input_entry.insert(0, "Toy Story (1995)")

    # ----- Events -----
    def on_mode_change(self, event=None):
        mode = self.mode_var.get()
        if "movie title" in mode:
            self.input_label.config(text="Movie Title:")
            self.input_entry.config(state="normal")
            self.input_entry.delete(0, tk.END)
            self.input_entry.insert(0, "Toy Story (1995)")
        elif "user ID" in mode:
            self.input_label.config(text="User ID:")
            self.input_entry.config(state="normal")
            self.input_entry.delete(0, tk.END)
            self.input_entry.insert(0, "1")
        else:
            self.input_label.config(text="(No input needed)")
            self.input_entry.delete(0, tk.END)
            self.input_entry.config(state="disabled")

    def on_recommend(self):
        mode = self.mode_var.get()
        self.result_text.delete("1.0", tk.END)

        if "movie title" in mode:
            title = self.input_entry.get().strip()
            if not title:
                messagebox.showwarning("Input required", "Please enter a movie title.")
                return
            recs = recommend_content_based(title, self.movies, self.tfidf_matrix,
                                           self.knn_model, self.title_to_index, top_n=5)
            header = f"Content-based recommendations for: {title}\n\n"
            self.animate_result(header + "\n".join("- " + r for r in recs))

        elif "user ID" in mode:
            user_str = self.input_entry.get().strip()
            if not user_str:
                messagebox.showwarning("Input required", "Please enter a user ID.")
                return
            try:
                user_id = int(user_str)
            except ValueError:
                messagebox.showerror("Invalid input", "User ID must be an integer.")
                return

            recs = recommend_collaborative(user_id, self.movies,
                                           self.user_movie_matrix, self.user_similarity_df, top_n=5)
            header = f"Collaborative recommendations for user: {user_id}\n\n"
            self.animate_result(header + "\n".join("- " + r for r in recs))

        else:
            recs = get_top_popular_movies(self.movies, top_n=10, min_votes=1)
            header = "Top popular movies:\n\n"
            self.animate_result(header + "\n".join("- " + r for r in recs))

    # ----- Typing animation -----
    def animate_result(self, full_text, delay=15):
        self.animation_text = full_text
        self.animation_index = 0
        self.result_text.delete("1.0", tk.END)
        self._animate_step(delay)

    def _animate_step(self, delay):
        if self.animation_index < len(self.animation_text):
            self.result_text.insert(tk.END, self.animation_text[self.animation_index])
            self.result_text.see(tk.END)
            self.animation_index += 1
            self.root.after(delay, lambda: self._animate_step(delay))


# ===================== RUN =====================

if __name__ == "__main__":
    root = tk.Tk()
    app = MovieRecommenderApp(root)
    root.mainloop()
