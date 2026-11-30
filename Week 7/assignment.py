import numpy as np
from sklearn.datasets import fetch_california_housing, load_iris, fetch_20newsgroups
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score, mean_squared_error, confusion_matrix, classification_report, recall_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

X1, y1 = fetch_california_housing(return_X_y=True)
X1_tr, X1_te, y1_tr, y1_te = train_test_split(X1, y1, test_size=0.2, random_state=1)

models = {
    "Model 1 (Linear)": LinearRegression(),
    "Model 2 (AdaBoost)": AdaBoostRegressor(random_state=1),
    "Model 3 (DecisionTree)": DecisionTreeRegressor(random_state=1),
}

print("--- Q1 ---")
for name, model in models.items():
    model.fit(X1_tr, y1_tr)
    preds = model.predict(X1_te)
    r2 = r2_score(y1_te, preds)
    rmse = np.sqrt(mean_squared_error(y1_te, preds))
    print(f"{name}: R2 = {r2:.4f}, RMSE = {rmse:.4f}")

X2, y2 = load_iris(return_X_y=True)
X2_tr, X2_te, y2_tr, y2_te = train_test_split(X2, y2, test_size=0.33, random_state=1)

clf = LogisticRegression(random_state=1)
clf.fit(X2_tr, y2_tr)
y2_pred = clf.predict(X2_te)
cm = confusion_matrix(y2_te, y2_pred)
misclassified = int((y2_te != y2_pred).sum())
recall_c1 = recall_score(y2_te, y2_pred, average=None)[1]

print("\n--- Q2 & Q3 ---")
print("Confusion Matrix:\n", cm)
print(classification_report(y2_te, y2_pred))
print(f"Q2 Misclassified samples: {misclassified}")
print(f"Q3 Recall for class 1: {recall_c1:.2f}")

X4, y4 = fetch_20newsgroups(subset="train", return_X_y=True)
X4_vec = TfidfVectorizer().fit_transform(X4)

print("\n--- Q4 ---")
print("Shape of X:", X4_vec.shape)

X5_tr, X5_val, y5_tr, y5_val = train_test_split(X4_vec, y4, test_size=0.3, random_state=1)
nb = MultinomialNB()
nb.fit(X5_tr, y5_tr)
val_score = nb.score(X5_val, y5_val)

print("\n--- Q5 ---")
print(f"Validation score: {val_score:.4f} (raw: {val_score})")