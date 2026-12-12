import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv("/Users/prajwalkhodake/IITM BS/MLP/Week 10/dataset_ga_10_part_2.csv")
print(df.head())
print("Shape:", df.shape)

ratings = df.copy()
if ratings.shape[1] > 10:
    ratings = ratings.iloc[:, -10:]

ratings.index = list("ABCDEFGHIJ")[:len(ratings)]
ratings.columns = [f"User {i + 1}" for i in range(ratings.shape[1])]

filled = ratings.fillna(0)

user_sim = pd.DataFrame(
    cosine_similarity(filled.T),
    index=ratings.columns,
    columns=ratings.columns
)

pairs = [
    ("User 8", "User 10"),
    ("User 1", "User 9"),
    ("User 2", "User 5"),
    ("User 7", "User 3")
]

print("\nQ4 - Cosine Similarity:")
for u1, u2 in pairs:
    print(f"{u1} & {u2}: {user_sim.loc[u1, u2]:.6f}")

pearson_sim = ratings.replace(0, np.nan).corr()
print("\nQ4 - Pearson Correlation (for comparison):")
for u1, u2 in pairs:
    print(f"{u1} & {u2}: {pearson_sim.loc[u1, u2]:.6f}")

target_user = "User 1"
target_item = "J"

other_users = [u for u in ratings.columns if u != target_user]
item_j_ratings = ratings.loc[target_item, other_users]
sims = user_sim.loc[target_user, other_users]

rated_mask = item_j_ratings.notna() & (item_j_ratings != 0)
pred_rated_only = (sims[rated_mask] * item_j_ratings[rated_mask]).sum() / sims[rated_mask].abs().sum()

pred_all = (sims * filled.loc[target_item, other_users]).sum() / sims.abs().sum()

user_means = ratings.replace(0, np.nan).mean(axis=0)
pred_centered = user_means[target_user] + (
    (sims[rated_mask] * (item_j_ratings[rated_mask] - user_means[other_users][rated_mask])).sum()
    / sims[rated_mask].abs().sum()
)

print("\nQ5 - Predicted Rating (Item J, User 1):")
print(f"Weighted avg (users who rated J): {pred_rated_only:.4f}")
print(f"Weighted avg (all other users):   {pred_all:.4f}")
print(f"Mean-centered weighted avg:       {pred_centered:.4f}")