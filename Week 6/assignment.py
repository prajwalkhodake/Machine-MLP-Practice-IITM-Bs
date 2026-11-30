import warnings
warnings.filterwarnings('ignore')

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import VotingClassifier, BaggingClassifier, RandomForestClassifier, GradientBoostingClassifier

# ==========================================
# Common Instructions (Data Loading & Split)
# ==========================================
# Load the wine dataset
X, y = load_wine(return_X_y=True)

# Split the dataset into train and test set with 70:30 ratio with random_state = 1
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=1)

# ==========================================
# Questions 1 & 2: Logistic Regression
# ==========================================
# Train a Logistic Regression model
log_reg = LogisticRegression(max_iter=10000, C=0.5, random_state=1, solver='sag')
log_reg.fit(X_train, y_train)

# Q1: Compute the accuracy on the test data.
acc_log_reg = log_reg.score(X_test, y_test)
print(f"Question 1 (Accuracy of Logistic Regression): {acc_log_reg:.3f}")

# Q2: How many iterations did the algorithm take to converge?
iterations = log_reg.n_iter_[0]
print(f"Question 2 (Iterations to converge): {iterations}")

# ==========================================
# Questions 3 & 4: Decision Tree + GridSearchCV
# ==========================================
# Perform Hyperparameter tuning on a decision tree classifier
dt = DecisionTreeClassifier(random_state=1)
params_dt = {
    'criterion': ['entropy', 'gini'],
    'splitter': ['random', 'best'],
    'min_samples_leaf': [2, 4, 6, 8, 10],
    'max_depth': [3, 4, 5, 6]
}

grid_dt = GridSearchCV(estimator=dt, param_grid=params_dt, cv=4)
grid_dt.fit(X_train, y_train)

# Q3: What is the accuracy of the model on the test data?
acc_dt = grid_dt.score(X_test, y_test)
print(f"\nQuestion 3 (Accuracy of tuned Decision Tree): {acc_dt:.3f}")

# Q4: What is the value of best max_depth after training with GridSearchCV?
best_max_depth = grid_dt.best_params_['max_depth']
print(f"Question 4 (Best max_depth): {best_max_depth}")

# ==========================================
# Questions 5 & 6: AdaBoost + GridSearchCV
# ==========================================
# Perform Hyperparameter tuning on an adaboost classifier
ada = AdaBoostClassifier(random_state=1)
params_ada = {
    'n_estimators': [100, 500, 1000],
    'learning_rate': [0.5, 1, 2]
}

grid_ada = GridSearchCV(estimator=ada, param_grid=params_ada, cv=4)
grid_ada.fit(X_train, y_train)

# Q5: What is the accuracy of the model on the test data?
acc_ada = grid_ada.score(X_test, y_test)
print(f"\nQuestion 5 (Accuracy of tuned AdaBoost): {acc_ada:.3f}")

# Q6: What is the value of best n_estimators after training with GridSearchCV?
best_n_estimators = grid_ada.best_params_['n_estimators']
print(f"Question 6 (Best n_estimators): {best_n_estimators}")

# ==========================================
# Question 7: Voting Classifier
# ==========================================
# Train a voting classifier by making use of the following estimators
bag_clf = BaggingClassifier(random_state=1)
rf_clf = RandomForestClassifier(random_state=1)
gb_clf = GradientBoostingClassifier(random_state=1)

voting_clf = VotingClassifier(
    estimators=[
        ('bagging', bag_clf), 
        ('random_forest', rf_clf), 
        ('gradient_boosting', gb_clf)
    ]
)

voting_clf.fit(X_train, y_train)

# Q7: What is the accuracy of the model on the test data?
acc_voting = voting_clf.score(X_test, y_test)
print(f"\nQuestion 7 (Accuracy of Voting Classifier): {acc_voting:.3f}")