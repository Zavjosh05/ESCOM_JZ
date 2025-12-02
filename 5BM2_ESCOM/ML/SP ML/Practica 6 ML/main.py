import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

plt.style.use("dark_background")

iris = pd.read_csv("iris_1.csv")
emails = pd.read_csv("emails_1.csv")

X_iris = iris.iloc[:, :-1]
y_iris = iris.iloc[:, -1]

X_emails = emails.iloc[:, 1:-1]
y_emails = emails.iloc[:, -1]

datasets = {
    "Iris": (X_iris, y_iris),
    "Emails": (X_emails, y_emails)
}

configs = [
    {"n_neighbors": 1, "weights": "uniform"},
    {"n_neighbors": 10, "weights": "uniform"},
    {"n_neighbors": 10, "weights": "distance"}
]

tabla1 = []
mejores = {}

print("\n\n==============================================================")
print("                     TABLA 1 - VALIDACIÓN K=3")
print("==============================================================")

# -------------------------------
# VALIDACIÓN CRUZADA K=3
# -------------------------------
for nombre, (X, y) in datasets.items():

    print(f"\n\n=========================  {nombre.upper()}  =========================")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, shuffle=True, random_state=0
    )

    datasets[nombre] = (X_train, X_test, y_train, y_test)

    kf = KFold(n_splits=3)

    promedios = []

    for cfg in configs:
        vecinos = cfg["n_neighbors"]
        pesos = cfg["weights"]

        print(f"\nVecinos: {vecinos}   |   Pesos: {pesos}")
        print("--------------------------------------------------------")

        fold_accs = []
        fold_num = 1

        for train_idx, val_idx in kf.split(X_train):
            X_tr = X_train.iloc[train_idx]
            y_tr = y_train.iloc[train_idx]
            X_val = X_train.iloc[val_idx]
            y_val = y_train.iloc[val_idx]

            knn = KNeighborsClassifier(n_neighbors=vecinos, weights=pesos)
            knn.fit(X_tr, y_tr)
            pred = knn.predict(X_val)
            acc = accuracy_score(y_val, pred)
            fold_accs.append(acc)

            print(f"Pliegue {fold_num}   |   Accuracy: {acc:.4f}")

            tabla1.append([nombre, vecinos, pesos, fold_num, acc])
            fold_num += 1

        prom = np.mean(fold_accs)
        promedios.append((cfg, prom))

        print("--------------------------------------------------------")
        print(f"PROMEDIO: {prom:.4f}")

    best = max(promedios, key=lambda x: x[1])
    mejores[nombre] = best[0]

tabla2 = []
matrices_conf = []

print("\n\n==============================================================")
print("                     TABLA 2 - PRUEBAS FINALES")
print("==============================================================\n")

for nombre, (X_train, X_test, y_train, y_test) in datasets.items():

    print(f"\n------------------  {nombre.upper()}  ------------------")

    # NAIVE BAYES
    nb = GaussianNB()
    nb.fit(X_train, y_train)
    pred_nb = nb.predict(X_test)
    acc_nb = accuracy_score(y_test, pred_nb)

    print("\nNaive Bayes:")
    print(f"Accuracy: {acc_nb:.4f}")
    print(classification_report(y_test, pred_nb, digits=4))

    tabla2.append([nombre, "Naive Bayes", "-", "-", acc_nb])
    matrices_conf.append((nombre, "Naive Bayes", y_test, pred_nb))

    # KNN FINAL
    best = mejores[nombre]
    k = best["n_neighbors"]
    w = best["weights"]

    knn = KNeighborsClassifier(n_neighbors=k, weights=w)
    knn.fit(X_train, y_train)
    pred_knn = knn.predict(X_test)
    acc_knn = accuracy_score(y_test, pred_knn)

    print(f"\nKNN (k={k}, pesos={w}):")
    print(f"Accuracy: {acc_knn:.4f}")
    print(classification_report(y_test, pred_knn, digits=4))

    tabla2.append([nombre, "KNN", k, w, acc_knn])
    matrices_conf.append((nombre, f"KNN k={k} w={w}", y_test, pred_knn))


print("\n\n==============================================================")
print("                   TABLA DE RESULTADOS FINALES")
print("==============================================================\n")

print("Dataset   | Clasificador    | Vecinos | Pesos        | Accuracy")
print("---------------------------------------------------------------------")

for row in tabla2:
    print(f"{row[0]:9} | {row[1]:15} | {str(row[2]):7} | {str(row[3]):11} | {row[4]:.4f}")


# -------------------------------
# MATRICES DE CONFUSIÓN
# -------------------------------
fig, axs = plt.subplots(2, 2, figsize=(13, 10))
axs = axs.ravel()

for i, (nombre, clf, y_true, y_pred) in enumerate(matrices_conf):
    cm = confusion_matrix(y_true, y_pred)

    ax = axs[i]
    disp = ConfusionMatrixDisplay(cm)
    disp.plot(
        ax=ax,
        cmap="magma",
        colorbar=False
    )

    ax.set_title(f"{nombre} — {clf}", color="#ffcc66", fontsize=13)
    ax.grid(color="gray", linestyle="--", linewidth=0.5, alpha=0.3)
    ax.set_facecolor("#000000")

plt.tight_layout()
plt.show()
