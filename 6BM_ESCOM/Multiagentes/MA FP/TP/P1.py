import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree
from sklearn.cluster import KMeans

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)

# Cargar dataset de cancer de mama

data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

print("Clases:", data.target_names)
print("Dimensiones:", X.shape)
print(y.value_counts())

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

modelo_logistico = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

modelo_logistico.fit(X_train, y_train)

y_pred_log = modelo_logistico.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred_log))
print("Precision:", precision_score(y_test, y_pred_log))
print("Recall", recall_score(y_test, y_pred_log))
print("F1", f1_score(y_test, y_pred_log))
print("Matriz de confusion:")
print(confusion_matrix(y_test, y_pred_log))

#####

modelo_arbol_clasificacion = DecisionTreeClassifier(
    max_depth=4,
    random_state=42
)

modelo_arbol_clasificacion.fit(X_train, y_train)

y_pred_tree = modelo_arbol_clasificacion.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred_tree))
print("Precision:", precision_score(y_test, y_pred_tree))
print("Recall:", recall_score(y_test, y_pred_tree))
print("F1:", f1_score(y_test, y_pred_tree))
print("Matriz de confusion:")
print(confusion_matrix(y_test, y_pred_tree))