import numpy as np #=== computo numerico
import pandas as pd #=== Uso de dataframes
import seaborn as sns #=== visualizacion de estadisticas
import matplotlib.pyplot as plt #=== manejo de graficos

from sklearn.model_selection import train_test_split
#=== dividir los datos de entrenamiento/prueba

from sklearn.compose import ColumnTransformer
#=== convertir columnas numericas vs categorias

from sklearn.pipeline import Pipeline
#=== para encadenar los pasos

from sklearn.preprocessing import OneHotEncoder, StandardScaler
#===OneHotEncoder convertir categorias 0/1
#=== StandardScaler par estandarizar valores

from sklearn.impute import SimpleImputer
#=== rellenar los valores faltantes

from sklearn.linear_model import LogisticRegression
#=== modelo de clasificacion

from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
#=== exactitud, matriz de confusion, precision por clase

#=== Carga de datos:
df = sns.load_dataset("titanic")

print("Columnas:", df.columns)
print(df.head())

#=== Etapa: Muestreo (Sample)
features = ["pclass","sex","age","sibsp","parch","fare","embarked"]
target = "survived"

X = df[features]
y = df[target]

#=== Dividir la muestra
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42, stratify= y)

print("\nTrain:", X_train.shape, "Test:", X_test.shape)
print("Train:", y_train.mean(), "Test:", y_test.mean())

#=== Etapa: Explorar (Explorer)
print("\n",X_train.dtypes)
print("\n",X_train.isna().sum()) #Indicar cuando tenemos valores faltantes o no

surv_by_sex = df.groupby("sex")["survived"].mean() #Personas que sobrevivieron agrupadas por genero

print("\n",surv_by_sex)

#=== Grafica de la probabilidad de supervivencia por genero
surv_by_sex.plot(kind="bar")
plt.title("Probabilidad promedio de sobreivir por sexo")
plt.show()

#=== Grafica de la probabilidad de supervivencia por edad

surv_by_age = df.groupby("age")["survived"].mean()
print("\nSurvey by age\n",surv_by_age)

surv_by_age.plot(kind="bar")
plt.title("Probabilidad promedio de sobreivir por edad")
plt.show()

#=== Etapa: Modificacion (Modify)
numeric_features = ["age","sibsp","parch","fare","pclass"]
categorical_features = ["sex","embarked"]

numeric_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='median')),
                                      ("scaler", StandardScaler())
                                      ])

categorical_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='most_frequent')),
                                          ("onehot", OneHotEncoder(handle_unknown='ignore'))
                                          ])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])


#=== Etapa: Modelado (Model)

model = LogisticRegression(max_iter=1000)

clf = Pipeline(steps=[('preprocessor', preprocessor),('model', model)])

clf.fit(X_train, y_train)

#=== Etapa Evluacion (assess)
y_pred = clf.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
#=== Calculo: total de aciertos / total de casos

print(confusion_matrix(y_test, y_pred))

print(classification_report(y_test, y_pred))

# Mediana utlizada para eliminar los outliers

#=== 1) Grafica por rango de edades
age_rang = pd.cut(df['age'], 10, precision=0)
surv_by_range_age = df.groupby(age_rang)["survived"].mean()
surv_by_range_age.plot(kind="bar")
plt.title("Probabilidad promedio de sobrevivir por edad")
plt.show()
#=== 2) Agregar la variable alone

#== Etapa: Muestre (Sample)
features = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked", "alone"]

target = "survived"

X = df[features]
y = df[target]
#=== Dividir la muestra
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

categorical_features = ["sex", "embarked", "alone"]

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer =  Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(transformers=[("num", numeric_transformer, numeric_features),("cat", categorical_transformer, categorical_features)])

model = LogisticRegression(max_iter=1000)

clf = Pipeline(steps=[("preprocessor", preprocessor),("model", model)])

clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

print(confusion_matrix(y_test, y_pred))

print(classification_report(y_test, y_pred))

#=== 3) Utilizar el modelo DecisionTreeClassifier para comparar

from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier()
clf = Pipeline(steps=[("preprocessor", preprocessor),("model", model)])
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))