from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV

def train_models(X_train, y_train, cv, scoring):
    models = {
        "LogReg": (LogisticRegression(max_iter=1000), {"C": [0.1, 1]}),
        "RF": (RandomForestClassifier(), {"n_estimators": [100]}),
        "GB": (GradientBoostingClassifier(), {"learning_rate": [0.1]}),
        "SVM": (SVC(probability=True), {"C": [1]}),
        "KNN": (KNeighborsClassifier(), {"n_neighbors": [5]})
    }

    trained = {}
    for name, (model, params) in models.items():
        grid = GridSearchCV(model, params, cv=cv, scoring=scoring)
        grid.fit(X_train, y_train)
        trained[name] = grid.best_estimator_
    return trained
