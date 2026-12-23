import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Sample Movie Dataset (Replace with TMDB 5000 or MovieLens CSV for larger scale)
movies_data = {
    "title": [
        "Inception", "Interstellar", "The Dark Knight", "The Matrix",
        "Shutter Island", "The Prestige", "Avengers: Endgame", "Iron Man",
        "Toy Story", "Finding Nemo", "The Lion King", "Titanic",
        "The Notebook", "La La Land", "Parasite", "Knives Out"
    ],
    "genres": [
        "Sci-Fi Action Thriller", "Sci-Fi Adventure Drama", "Action Crime Drama", "Sci-Fi Action",
        "Mystery Thriller Drama", "Drama Mystery Sci-Fi", "Action Adventure Sci-Fi", "Action Adventure Sci-Fi",
        "Animation Adventure Comedy", "Animation Adventure Family", "Animation Adventure Drama", "Drama Romance",
        "Drama Romance", "Comedy Drama Music Romance", "Thriller Drama Comedy", "Comedy Crime Mystery"
    ],
    "overview": [
        "A thief enters people's dreams to steal secrets and plant an idea.",
        "Explorers travel through a wormhole in space to save humanity.",
        "Batman faces the Joker, a criminal mastermind wreaking havoc on Gotham.",
        "A hacker discovers reality is a simulation and joins a rebellion.",
        "A detective investigates a psychiatric facility on a remote island.",
        "Two rival magicians engage in a battle to create the ultimate illusion.",
        "Superheroes assemble to reverse the destruction caused by Thanos.",
        "A billionaire engineer builds a high-tech armored suit to fight evil.",
        "A cowboy doll feels threatened when a new spaceman toy arrives.",
        "A clownfish searches the ocean to rescue his captured son.",
        "A young lion prince flees his kingdom and learns his true destiny.",
        "Two passengers from different social classes fall in love aboard a doomed ship.",
        "A young couple falls in love in the 1940s despite social differences.",
        "A jazz pianist and an aspiring actress fall in love in Los Angeles.",
        "A poor family schemes to become employed by a wealthy household.",
        "A detective investigates the mysterious death of a wealthy crime novelist."
    ]
}

df = pd.DataFrame(movies_data)

# 2. Combine Features into a Single Text Column
df["combined_features"] = df["genres"] + " " + df["overview"]

# 3. Vectorize Combined Text Features
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(df["combined_features"])

# 4. Compute Cosine Similarity Matrix
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# 5. Recommendation Function
def recommend_movies(movie_title: str, top_n: int = 5):
    matches = df[df["title"].str.lower() == movie_title.lower()]
    if matches.empty:
        return f"Movie '{movie_title}' not found in dataset."

    idx = matches.index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # Exclude the movie itself (index 0) and take top_n results
    top_movies = sim_scores[1 : top_n + 1]
    results = []
    for i, score in top_movies:
        results.append((df.iloc[i]["title"], df.iloc[i]["genres"], round(score, 3)))
    return results

# 6. Run Sample Recommendations
if __name__ == "__main__":
    query_movie = "Inception"
    print(f"Top recommendations for '{query_movie}':\n")
    recs = recommend_movies(query_movie, top_n=5)
    if isinstance(recs, str):
        print(recs)
    else:
        for rank, (title, genre, score) in enumerate(recs, start=1):
            print(f"{rank}. {title} ({genre}) — Similarity Score: {score}")
