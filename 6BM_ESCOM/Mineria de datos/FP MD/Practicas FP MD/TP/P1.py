##Zavaleta Guerrero Joshua Ivan
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer, fetch_california_housing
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
    ("model", LogisticRegression(max_iter=10000))
])

modelo_logistico.fit(X_train, y_train)

y_pred_log = modelo_logistico.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred_log))
print("Precision:", precision_score(y_test, y_pred_log))
print("Recall:", recall_score(y_test, y_pred_log))
print("F1:", f1_score(y_test, y_pred_log))
print("Matriz de confusión:")
print(confusion_matrix(y_test, y_pred_log))

modelo_arbol_clasificacion = DecisionTreeClassifier(max_depth=4, random_state=42)

modelo_arbol_clasificacion.fit(X_train, y_train)

y_pred_tree = modelo_arbol_clasificacion.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred_tree))
print("Precision:", precision_score(y_test, y_pred_tree))
print("Recall:", recall_score(y_test, y_pred_tree))
print("F1:", f1_score(y_test, y_pred_tree))
print("Matriz de confusión:")
print(confusion_matrix(y_test, y_pred_tree))

plot_tree(
    modelo_arbol_clasificacion,
    feature_names=data.feature_names,
    class_names=data.target_names,
    filled=True,
    rounded=True,
    max_depth=3
)

plt.title("Árbol de clasificación")
plt.show()

housing = fetch_california_housing()

X_reg = pd.DataFrame(housing.data, columns=housing.feature_names)
y_reg = pd.Series(housing.target, name="MedHouseValue")

print(X_reg.head())
print("Dimensiones:", X_reg.shape)

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

modelo_lineal = LinearRegression()
modelo_lineal.fit(X_train_reg, y_train_reg)

y_pred_lineal = modelo_lineal.predict(X_test_reg)

mae_lineal = mean_absolute_error(y_test_reg, y_pred_lineal)
mse_lineal = mean_squared_error(y_test_reg, y_pred_lineal)
rmse_lineal = np.sqrt(mse_lineal)
r2_lineal = r2_score(y_test_reg, y_pred_lineal)

print("MAE:", mae_lineal)
print("MSE:", mse_lineal)
print("RMSE:", rmse_lineal)
print("R2:", r2_lineal)

modelo_arbol_regresion = DecisionTreeRegressor(max_depth=6, random_state=42)
modelo_arbol_regresion.fit(X_train_reg, y_train_reg)
y_pred_tree_reg = modelo_arbol_regresion.predict(X_test_reg)


mae_tree = mean_absolute_error(y_test_reg, y_pred_tree_reg)
mse_tree = mean_squared_error(y_test_reg, y_pred_tree_reg)
rmse_tree = np.sqrt(mse_tree)
r2_tree = r2_score(y_test_reg, y_pred_tree_reg)

print("Modelo de arbol de regresion")
print(f"MAE: {mae_tree}")
print(f"MSE: {mse_tree}")
print(f"RMSE: {rmse_tree}")
print(f"R2: {r2_tree}\n")

X_cluster = X_reg[["MedInc", "AveRooms"]].copy()

scaler = StandardScaler()
X_cluster_scaled = scaler.fit_transform(X_cluster)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

clusters = kmeans.fit_predict(X_cluster_scaled)

X_cluster["grupo"] = clusters

print(X_cluster.head())

silhouette = silhouette_score(X_cluster_scaled, clusters)

print("Silhouette Score:", silhouette)

plt.figure(figsize=(8, 6))
#
plt.scatter(X_cluster["MedInc"], X_cluster["AveRooms"], c = X_cluster["grupo"], alpha = 0.5)
#
plt.xlabel("Ingreso medio")
plt.ylabel("Promedio de habitaciones")
plt.title("Agrupamiento de viviendas con K-Means")
plt.show()

print("*"*50)

print("CLASIFICACIÓN")

print("\tREGRESIÓN LOGÍSTICA\t")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

modelo_logistico = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=10000))
])

modelo_logistico.fit(X_train, y_train)

y_pred_log = modelo_logistico.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred_log))
print("Precision:", precision_score(y_test, y_pred_log))
print("Recall:", recall_score(y_test, y_pred_log))
print("F1:", f1_score(y_test, y_pred_log))
print("Matriz de confusión:")
print(confusion_matrix(y_test, y_pred_log))

print("\tÁRBOL DE 3\t")

modelo_arbol_clasificacion = DecisionTreeClassifier(max_depth=3, random_state=42)

modelo_arbol_clasificacion.fit(X_train, y_train)

y_pred_tree_3 = modelo_arbol_clasificacion.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred_tree_3))
print("Precision:", precision_score(y_test, y_pred_tree_3))
print("Recall:", recall_score(y_test, y_pred_tree_3))
print("F1:", f1_score(y_test, y_pred_tree_3))
print("Matriz de confusión:")
print(confusion_matrix(y_test, y_pred_tree_3))

plot_tree(
    modelo_arbol_clasificacion,
    feature_names=data.feature_names,
    class_names=data.target_names,
    filled=True,
    rounded=True,
    max_depth=3
)

plt.title("Árbol de clasificación")
plt.show()

print("\tÁRBOL DE 6\t")

modelo_arbol_clasificacion = DecisionTreeClassifier(max_depth=6, random_state=42)

modelo_arbol_clasificacion.fit(X_train, y_train)

y_pred_tree_6 = modelo_arbol_clasificacion.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred_tree_6))
print("Precision:", precision_score(y_test, y_pred_tree_6))
print("Recall:", recall_score(y_test, y_pred_tree_6))
print("F1:", f1_score(y_test, y_pred_tree_6))
print("Matriz de confusión:")
print(confusion_matrix(y_test, y_pred_tree_6))

plot_tree(
    modelo_arbol_clasificacion,
    feature_names=data.feature_names,
    class_names=data.target_names,
    filled=True,
    rounded=True,
    max_depth=6
)

print("*"*50)

print("REGRESIÓN")

print("\tREGRESIÓN LINEAL\t")

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

modelo_lineal = LinearRegression()
modelo_lineal.fit(X_train_reg, y_train_reg)

y_pred_lineal = modelo_lineal.predict(X_test_reg)

mae_lineal = mean_absolute_error(y_test_reg, y_pred_lineal)
mse_lineal = mean_squared_error(y_test_reg, y_pred_lineal)
rmse_lineal = np.sqrt(mse_lineal)
r2_lineal = r2_score(y_test_reg, y_pred_lineal)

print("MAE:", mae_lineal)
print("MSE:", mse_lineal)
print("RMSE:", rmse_lineal)
print("R2:", r2_lineal)

print("\tÁRBOL DE 3\t")

modelo_arbol_regresion = DecisionTreeRegressor(max_depth=3, random_state=42)
modelo_arbol_regresion.fit(X_train_reg, y_train_reg)
y_pred_tree_reg_3 = modelo_arbol_regresion.predict(X_test_reg)

mae_tree_3 = mean_absolute_error(y_test_reg, y_pred_tree_reg_3)
mse_tree_3 = mean_squared_error(y_test_reg, y_pred_tree_reg_3)
rmse_tree_3 = np.sqrt(mse_tree_3)
r2_tree_3 = r2_score(y_test_reg, y_pred_tree_reg_3)

print("Modelo de arbol de regresion")
print(f"MAE: {mae_tree_3}")
print(f"MSE: {mse_tree_3}")
print(f"RMSE: {rmse_tree_3}")
print(f"R2: {r2_tree_3}\n")

print("\tÁRBOL DE 8\t")

modelo_arbol_regresion = DecisionTreeRegressor(max_depth=8, random_state=42)
modelo_arbol_regresion.fit(X_train_reg, y_train_reg)
y_pred_tree_reg_8 = modelo_arbol_regresion.predict(X_test_reg)

mae_tree_8 = mean_absolute_error(y_test_reg, y_pred_tree_reg_8)
mse_tree_8 = mean_squared_error(y_test_reg, y_pred_tree_reg_8)
rmse_tree_8 = np.sqrt(mse_tree)
r2_tree_8 = r2_score(y_test_reg, y_pred_tree_reg_8)

print("Modelo de arbol de regresion")
print(f"MAE: {mae_tree_8}")
print(f"MSE: {mse_tree_8}")
print(f"RMSE: {rmse_tree_8}")
print(f"R2: {r2_tree_8}\n")

print("*"*50)

print("AGRUPAMIENTO")

X_cluster = X_reg[["MedInc", "AveRooms", "HouseAge"]].copy()

scaler = StandardScaler()
X_cluster_scaled = scaler.fit_transform(X_cluster)

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)

clusters = kmeans.fit_predict(X_cluster_scaled)

X_cluster["grupo"] = clusters

print(X_cluster.head())

silhouette = silhouette_score(X_cluster_scaled, clusters)

print("Silhouette Score:", silhouette)

plt.figure(figsize=(8, 6))

plt.scatter(X_cluster["MedInc"], X_cluster["AveRooms"], c = X_cluster["grupo"], alpha = 0.5)

plt.xlabel("Ingreso medio")
plt.ylabel("Promedio de habitaciones")
plt.title("Agrupamiento de viviendas con K-Means")
plt.show()