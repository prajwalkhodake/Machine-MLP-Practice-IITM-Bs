import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import AdaBoostRegressor
from sklearn.metrics import r2_score, mean_squared_error

# Load dataset
df = pd.read_csv('GA_5_dataset.csv')
X = df.drop(columns=['Credit_Limit'])
y = df['Credit_Limit']

# Standard IITM assignment split (Update test_size if preamble specifies 0.25 instead)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Questions 1 & 2: Linear Regression ---
lin_reg = LinearRegression(fit_intercept=False)
lin_reg.fit(X_train, y_train)
y_pred_lr = lin_reg.predict(X_test)
print(f"Q1: {r2_score(y_test, y_pred_lr):.3f}")
print(f"Q2: {np.argmax(np.abs(lin_reg.coef_))}")

# --- Questions 3 & 4: Ridge Regression ---
ridge_model = Ridge(solver='sag', tol=0.0005, random_state=42)
ridge_model.fit(X_train, y_train)
y_pred_ridge = ridge_model.predict(X_test)
print(f"Q3: {r2_score(y_test, y_pred_ridge):.3f}")
print(f"Q4: {ridge_model.intercept_:.3f}")

# --- Questions 5 & 6: Lasso Regression ---
lasso_model = Lasso(alpha=100, random_state=42)
lasso_model.fit(X_train, y_train)
y_pred_lasso = lasso_model.predict(X_test)
print(f"Q5: {r2_score(y_test, y_pred_lasso):.3f}")
coefs_in_range = np.sum((lasso_model.coef_ >= -1) & (lasso_model.coef_ <= 1))
print(f"Q6: {coefs_in_range}")

# --- Question 7: KNeighborsRegressor ---
knn = KNeighborsRegressor(n_neighbors=10, p=1)
knn.fit(X_train, y_train)
rmse_knn = np.sqrt(mean_squared_error(y_test, knn.predict(X_test)))
print(f"Q7: {rmse_knn:.3f}")

# --- Question 8: Decision Tree Regressor ---
dt = DecisionTreeRegressor(max_depth=10, min_samples_split=6, min_samples_leaf=6, random_state=42)
dt.fit(X_train, y_train)
rmse_dt = np.sqrt(mean_squared_error(y_test, dt.predict(X_test)))
print(f"Q8: {rmse_dt:.3f}")

# --- Questions 9 & 10: AdaBoostRegressor with GridSearchCV ---
ada = AdaBoostRegressor(random_state=42)
param_grid = {
    'n_estimators': [10, 50, 100, 200, 500],
    'learning_rate': [0.1, 0.5, 1, 2]
}
grid_search = GridSearchCV(ada, param_grid, cv=4)
grid_search.fit(X_train, y_train)

best_ada = grid_search.best_estimator_
print(f"Q9: {r2_score(y_test, best_ada.predict(X_test)):.3f}")
print(f"Q10: {best_ada.n_estimators}")


# import pandas as pd
# import numpy as np
# from sklearn.model_selection import train_test_split, GridSearchCV
# from sklearn.linear_model import LinearRegression, Ridge, Lasso
# from sklearn.neighbors import KNeighborsRegressor
# from sklearn.tree import DecisionTreeRegressor
# from sklearn.ensemble import AdaBoostRegressor
# from sklearn.metrics import r2_score, mean_squared_error

# df = pd.read_csv('GA_5_dataset.csv')
# X = df.drop(columns=['Credit_Limit'])
# y = df['Credit_Limit']

# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# lin_reg = LinearRegression(fit_intercept=False)
# lin_reg.fit(X_train, y_train)
# y_pred_lr = lin_reg.predict(X_test)
# print(f"Q1: {r2_score(y_test, y_pred_lr):.3f}")
# print(f"Q2: {np.argmax(np.abs(lin_reg.coef_))}")

# ridge_model = Ridge(solver='sag', tol=0.0005, random_state=42)
# ridge_model.fit(X_train, y_train)
# y_pred_ridge = ridge_model.predict(X_test)
# print(f"Q3: {r2_score(y_test, y_pred_ridge):.3f}")
# print(f"Q4: {ridge_model.intercept_:.3f}")

# lasso_model = Lasso(alpha=100, random_state=42)
# lasso_model.fit(X_train, y_train)
# y_pred_lasso = lasso_model.predict(X_test)
# print(f"Q5: {r2_score(y_test, y_pred_lasso):.3f}")
# coefs_in_range = np.sum((lasso_model.coef_ >= -1) & (lasso_model.coef_ <= 1))
# print(f"Q6: {coefs_in_range}")

# knn = KNeighborsRegressor(n_neighbors=10, p=1)
# knn.fit(X_train, y_train)
# rmse_knn = np.sqrt(mean_squared_error(y_test, knn.predict(X_test)))
# print(f"Q7: {rmse_knn:.3f}")

# dt = DecisionTreeRegressor(max_depth=10, min_samples_split=6, min_samples_leaf=6, random_state=42)
# dt.fit(X_train, y_train)
# rmse_dt = np.sqrt(mean_squared_error(y_test, dt.predict(X_test)))
# print(f"Q8: {rmse_dt:.3f}")

# ada = AdaBoostRegressor(random_state=42)
# param_grid = {
#     'n_estimators': [10, 50, 100, 200, 500],
#     'learning_rate': [0.1, 0.5, 1, 2]
# }
# grid_search = GridSearchCV(ada, param_grid, cv=4)
# grid_search.fit(X_train, y_train)

# best_ada = grid_search.best_estimator_
# print(f"Q9: {r2_score(y_test, best_ada.predict(X_test)):.3f}")
# print(f"Q10: {best_ada.n_estimators}")

# import numpy as np
# from sklearn.datasets import fetch_california_housing
# from sklearn.model_selection import train_test_split, GridSearchCV
# from sklearn.linear_model import LinearRegression, Ridge, Lasso
# from sklearn.neighbors import KNeighborsRegressor
# from sklearn.tree import DecisionTreeRegressor
# from sklearn.ensemble import AdaBoostRegressor
# from sklearn.metrics import r2_score, mean_squared_error

# # 1. Data Preparation
# # Adjust test_size and random_state if the assignment preamble specifies different values.
# X, y = fetch_california_housing(return_X_y=True)
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# # --- Questions 1 & 2: Linear Regression ---
# print("--- Questions 1 & 2 ---")
# lin_reg = LinearRegression(fit_intercept=False)
# lin_reg.fit(X_train, y_train)
# y_pred_lr = lin_reg.predict(X_test)
# print(f"Q1 (r2_score): {r2_score(y_test, y_pred_lr):.3f}")
# print(f"Q2 (highest absolute coefficient index): {np.argmax(np.abs(lin_reg.coef_))}")

# # --- Questions 3 & 4: Ridge Regression ---
# print("\n--- Questions 3 & 4 ---")
# ridge_model = Ridge(solver='sag', tol=0.0005, random_state=42)
# ridge_model.fit(X_train, y_train)
# y_pred_ridge = ridge_model.predict(X_test)
# print(f"Q3 (r2_score): {r2_score(y_test, y_pred_ridge):.3f}")
# print(f"Q4 (intercept_): {ridge_model.intercept_:.3f}")

# # --- Questions 5 & 6: Lasso Regression ---
# print("\n--- Questions 5 & 6 ---")
# lasso_model = Lasso(alpha=100, random_state=42)
# lasso_model.fit(X_train, y_train)
# y_pred_lasso = lasso_model.predict(X_test)
# print(f"Q5 (r2_score): {r2_score(y_test, y_pred_lasso):.3f}")
# coefs_in_range = np.sum((lasso_model.coef_ >= -1) & (lasso_model.coef_ <= 1))
# print(f"Q6 (coefficients in [-1, 1]): {coefs_in_range}")

# # --- Question 7: KNeighborsRegressor ---
# print("\n--- Question 7 ---")
# knn = KNeighborsRegressor(n_neighbors=10, p=1)
# knn.fit(X_train, y_train)
# rmse_knn = np.sqrt(mean_squared_error(y_test, knn.predict(X_test)))
# print(f"Q7 (RMSE): {rmse_knn:.3f}")

# # --- Question 8: Decision Tree Regressor ---
# print("\n--- Question 8 ---")
# dt = DecisionTreeRegressor(max_depth=10, min_samples_split=6, min_samples_leaf=6, random_state=42)
# dt.fit(X_train, y_train)
# rmse_dt = np.sqrt(mean_squared_error(y_test, dt.predict(X_test)))
# print(f"Q8 (RMSE): {rmse_dt:.3f}")

# # --- Questions 9 & 10: AdaBoostRegressor with GridSearchCV ---
# print("\n--- Questions 9 & 10 ---")
# ada = AdaBoostRegressor(random_state=42)
# param_grid = {
#     'n_estimators': [10, 50, 100, 200, 500],
#     'learning_rate': [0.1, 0.5, 1, 2]
# }
# grid_search = GridSearchCV(ada, param_grid, cv=4)
# grid_search.fit(X_train, y_train)

# best_ada = grid_search.best_estimator_
# print(f"Q9 (r2_score): {r2_score(y_test, best_ada.predict(X_test)):.3f}")
# print(f"Q10 (best n_estimators): {best_ada.n_estimators}")