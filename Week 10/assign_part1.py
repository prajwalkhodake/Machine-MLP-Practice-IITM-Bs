import json
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

with open("/Users/prajwalkhodake/IITM BS/MLP/Week 10/movies.json", "r") as f:
    data = json.load(f)

unique_genres = sorted({g for genres in data.values() for g in genres})

rows = {}
for movie, genres in data.items():
    rows[movie] = [1 if g in genres else 0 for g in unique_genres]

df = pd.DataFrame.from_dict(rows, orient="index", columns=unique_genres)

print("Q1 - Unique genres:", len(unique_genres))

sim_matrix = pd.DataFrame(
    cosine_similarity(df),
    index=df.index,
    columns=df.index
)

print("Q2 - Cosine similarity (Movie 1, Movie 10):", sim_matrix.loc["Movie 1", "Movie 10"])

top_similar = sim_matrix.loc["Movie 50"].drop("Movie 50").sort_values(ascending=False)
print("Q3 - Top 5:", list(top_similar.head(5).index))
print("\nTop 10 with scores:")
print(top_similar.head(10))