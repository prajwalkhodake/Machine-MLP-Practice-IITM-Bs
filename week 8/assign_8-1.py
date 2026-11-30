import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import RFECV
from sklearn.metrics import log_loss, classification_report, confusion_matrix

FILE_PATH = "dataset.csv"
df = pd.read_csv("/Users/prajwalkhodake/IITM BS/MLP/week 8/processed_data.csv")
print("Columns:", df.columns.tolist())

TARGET_COL = "sentiment"

df["text"] = df["text"].fillna("")

X = df.drop(columns=[TARGET_COL])
y = df[TARGET_COL]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0
)

cv_default = CountVectorizer(lowercase=True, stop_words=None)
cv_default.fit(X_train["text"])

cv_all_tokens = CountVectorizer(lowercase=True, stop_words=None, token_pattern=r"(?u)\b\w+\b")
cv_all_tokens.fit(X_train["text"])

split_unique = len(set(" ".join(X_train["text"]).lower().split()))

print("\n--- Q1: Unique Words in Train Text ---")
print("CountVectorizer (default):", len(cv_default.vocabulary_))
print("CountVectorizer (including 1-char words):", len(cv_all_tokens.vocabulary_))
print("Simple whitespace split:", split_unique)

num_cols = ["Land Area (Km²)"]
ord_cols = ["Density_Level", "Population_Group"]
nom_cols = ["Age of User", "Time of Tweet", "Continent"]
text_col = "text"

ord_categories = [["Low", "Medium", "High"], ["Low", "Medium", "High"]]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("ord", OrdinalEncoder(categories=ord_categories), ord_cols),
        ("nom", OneHotEncoder(sparse_output=False, drop="first"), nom_cols),
        (
            "txt",
            TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                max_features=5000,
                ngram_range=(1, 2),
                token_pattern=r"(?u)\b\w\w+\b|[@#]\w+",
                strip_accents="unicode",
            ),
            text_col,
        ),
    ]
)

X_train_proc = preprocessor.fit_transform(X_train)
X_test_proc = preprocessor.transform(X_test)

q2_sum = X_test_proc[:5].sum()
print(f"\n--- Q2: Sum of First 5 Rows of Transformed Test Matrix ---")
print(f"Exact: {q2_sum} | Rounded (2 decimals): {q2_sum:.2f}")

X_train_no_area = X_train_proc[:, 1:]
X_test_no_area = X_test_proc[:, 1:]

mnb = MultinomialNB()
mnb.fit(X_train_no_area, y_train)
y_prob_mnb = mnb.predict_proba(X_test_no_area)
q3_logloss = log_loss(y_test, y_prob_mnb, labels=mnb.classes_)

print(f"\n--- Q3: MultinomialNB Test Log Loss ---")
print(f"Log Loss: {q3_logloss:.4f} (2 decimals: {q3_logloss:.2f})")

rf = RandomForestClassifier(random_state=42)
rf.fit(X_train_proc, y_train)
y_pred_rf = rf.predict(X_test_proc)

print("\n--- Q4: RandomForest Error Analysis ---")
print("Classes:", rf.classes_)
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_rf, labels=rf.classes_))
print(classification_report(y_test, y_pred_rf))

rfecv = RFECV(
    estimator=LogisticRegression(random_state=42, max_iter=1000),
    step=100,
    n_jobs=-1,
)
rfecv.fit(X_train_proc, y_train)

print("\n--- Q5: RFECV Selected Features ---")
print("Number of selected features:", rfecv.n_features_)