# practica_knn_final.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

iris_path = 'iris_1.csv'
emails_path = 'emails_1.csv'

iris = pd.read_csv(iris_path)
emails = pd.read_csv(emails_path)

# Iris: primeras 4 columnas características, última columna clase
X_iris = iris.iloc[:, 0:4].copy()
y_iris = iris.iloc[:, -1].copy()

# Emails: primera columna id (no es característica), última columna es label (spam o not)
# Conservamos todas las filas; descartamos solo la columna id de X (no es eliminar datos)
X_emails = emails.iloc[:, 1:-1].copy()  # columnas de palabras
y_emails = emails.iloc[:, -1].copy()

datasets = {
    'iris': (X_iris, y_iris),
    'emails': (X_emails, y_emails)
}

# Parámetros a evaluar en validación
configs = [
    {'n_neighbors': 1, 'weights': 'uniform'},
    {'n_neighbors': 1, 'weights': 'distance'},
    {'n_neighbors': 10, 'weights': 'uniform'},
    {'n_neighbors': 10, 'weights': 'distance'},
]

# Tabla 1: validación cruzada (por dataset y configuración)
table1_rows = []

best_config_per_dataset = {}

for name, (X, y) in datasets.items():
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=0, shuffle=True, stratify=y if len(np.unique(y))>1 else None
    )

    datasets[name] = (X_train, X_test, y_train, y_test)

    kf = KFold(n_splits=3, shuffle=True, random_state=0)

    # Evaluar cada configuración
    results = []
    for cfg in configs:
        fold_accuracies = []
        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X_train, y_train), start=1):
            X_tr = X_train.iloc[train_idx]
            y_tr = y_train.iloc[train_idx]
            X_val = X_train.iloc[val_idx]
            y_val = y_train.iloc[val_idx]

            knn = KNeighborsClassifier(n_neighbors=cfg['n_neighbors'], weights=cfg['weights'])
            knn.fit(X_tr, y_tr)
            y_pred = knn.predict(X_val)
            acc = accuracy_score(y_val, y_pred)
            fold_accuracies.append(acc)
            # Añadir fila para tabla
            table1_rows.append({
                'Dataset': name,
                'Vecinos': cfg['n_neighbors'],
                'Pesos': cfg['weights'],
                'Pliegue': fold_idx,
                'Accuracy': acc
            })

        avg_acc = np.mean(fold_accuracies)
        results.append((cfg, fold_accuracies, avg_acc))

    # Seleccionar la mejor configuración (mayor promedio). En caso de empate, toma la primera.
    best = max(results, key=lambda x: x[2])
    best_cfg = best[0]
    best_avg = best[2]
    best_config_per_dataset[name] = {'config': best_cfg, 'val_avg': best_avg}

table1_df = pd.DataFrame(table1_rows)
table1_df = table1_df.sort_values(['Dataset', 'Vecinos', 'Pesos', 'Pliegue']).reset_index(drop=True)

table2_rows = []
confusion_plots = []  # guardar tuplas (dataset, clf_name, y_true, y_pred, labels)

for name, (X_train, X_test, y_train, y_test) in datasets.items():
    nb = GaussianNB()
    nb.fit(X_train, y_train)
    y_pred_nb = nb.predict(X_test)
    acc_nb = accuracy_score(y_test, y_pred_nb)
    table2_rows.append({
        'Dataset': name,
        'Clasificador': 'Naive Bayes',
        'Vecinos': '-',
        'Pesos': '-',
        'Accuracy': acc_nb
    })
    confusion_plots.append((name, 'Naive Bayes', y_test, y_pred_nb, np.unique(y_test)))

    # K-NN: usar la mejor configuración encontrada
    best_info = best_config_per_dataset[name]['config']
    knn_final = KNeighborsClassifier(n_neighbors=best_info['n_neighbors'], weights=best_info['weights'])
    knn_final.fit(X_train, y_train)
    y_pred_knn = knn_final.predict(X_test)
    acc_knn = accuracy_score(y_test, y_pred_knn)
    table2_rows.append({
        'Dataset': name,
        'Clasificador': 'K-NN',
        'Vecinos': best_info['n_neighbors'],
        'Pesos': best_info['weights'],
        'Accuracy': acc_knn
    })
    confusion_plots.append((name, f"K-NN (k={best_info['n_neighbors']}, w={best_info['weights']})", y_test, y_pred_knn, np.unique(y_test)))

# Crear DataFrames para impresión (Tablas)
table2_df = pd.DataFrame(table2_rows)

# --- Imprimir tablas en consola ---
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

print("\n=== Tabla 1: Validación cruzada (accuracies por pliegue y promedio) ===\n")
# Para mejorar lectura, mostramos también el promedio por (Dataset,Vecinos,Pesos)
avg_table = table1_df.groupby(['Dataset', 'Vecinos', 'Pesos']).agg({'Accuracy': ['mean']}).round(4)
avg_table.columns = ['Accuracy_promedio']
avg_table = avg_table.reset_index()
print(table1_df.to_string(index=False))
print("\nPromedios por configuración:\n")
print(avg_table.to_string(index=False))

print("\n=== Tabla 2: Resultados finales en conjunto de prueba ===\n")
print(table2_df.to_string(index=False))

# --- Imprimir reportes de clasificación ---
print("\n=== Reportes de clasificación (conjuntos de prueba) ===\n")
for (dataset_name, clf_name, y_true, y_pred, labels) in confusion_plots:
    print(f"\n--- {dataset_name.upper()}  |  {clf_name} ---")
    print(classification_report(y_true, y_pred, digits=4))

# --- Mostrar todas las matrices de confusión juntas en una sola ventana ---
n_plots = len(confusion_plots)
# Elegimos una rejilla que acomode los plots (por ejemplo 2x2 si n_plots==4)
ncols = 2
nrows = (n_plots + ncols - 1) // ncols

fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(6*ncols, 5*nrows))
axes = np.array(axes).reshape(-1)  # aplana para indexación fácil

for idx, (dataset_name, clf_name, y_true, y_pred, labels) in enumerate(confusion_plots):
    ax = axes[idx]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, include_values=True, xticks_rotation='horizontal')
    ax.set_title(f"{dataset_name.upper()} — {clf_name}")

# Si hay ejes vacíos (cuando n_plots no es exactamente nrows*ncols), los limpiamos
for j in range(n_plots, nrows*ncols):
    fig.delaxes(axes[j])

plt.tight_layout()
plt.show()