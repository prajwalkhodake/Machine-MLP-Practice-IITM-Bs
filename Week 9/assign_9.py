import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import accuracy_score

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00488/Live_20210128.csv"
df = pd.read_csv(url)

print("Q1 shape:", df.shape)
print("Q2 null features:", df.isnull().any().sum())
print("Q3 unique status_type:", df["status_type"].nunique())

df = df.dropna(axis=1)
y = LabelEncoder().fit_transform(df["status_type"])
X = df.drop(columns=["status_id", "status_type", "status_published"])
X_scaled = StandardScaler().fit_transform(X)

km2 = KMeans(n_clusters=2, random_state=10, n_init=10).fit(X_scaled)
print("Q4 inertia (k=2):", round(km2.inertia_, 2))

km4 = KMeans(n_clusters=4, random_state=10, n_init=10).fit(X_scaled)
print("Q5 accurate labels (k=4):", int((y == km4.labels_).sum()))

agg = AgglomerativeClustering(n_clusters=4, metric="euclidean", linkage="ward")
agg_labels = agg.fit_predict(X_scaled)
print("Q6 first row label:", agg_labels[0])
print("Q7 n_leaves:", agg.n_leaves_)
print("Q8 accuracy (%):", round(accuracy_score(y, agg_labels) * 100, 2))