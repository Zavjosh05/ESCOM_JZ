import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report,confusion_matrix, ConfusionMatrixDisplay

url= "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
df= pd.read_csv(url)

print("Visualización inicial de los datos:")
display(df.head())
df.info()

filter_seniorCiti = df[df['SeniorCitizen'] == 1]
count_filter = filter_seniorCiti["Churn"].value_counts()
print(f"El número de personas que abandonaron o no el servicio es: {df['Churn'].value_counts()}")
print(f'Donde el número de personas mayores de edad abandonaron el servicio es: {count_filter}')
count_filter.plot(kind="bar")
plt.title("Cuantas personas mayores de edad abandonaron el servicio")
plt.show()

filter_partner = df[df['Partner'] == "Yes"]
count_filter = filter_partner["Churn"].value_counts()
print(f'Donde el número de personas con pareja que abandonaron el servicio es: {count_filter}')
count_filter.plot(kind="bar")
plt.title("Cuantas personas con pareja abandonaron el servicio")
plt.show()

filter_partner = df[df['Partner'] == "No"]
count_filter = filter_partner["Churn"].value_counts()
print(f'Donde el número de personas sin pareja que abandonaron el servicio es: {count_filter}')
count_filter.plot(kind="bar")
plt.title("Cuantas personas sin pareja abandonaron el servicio")
plt.show()

filter_dependents = df[df['Dependents'] == "Yes"]
count_filter = filter_dependents["Churn"].value_counts()
print(f'Donde el número de personas que tienen personas que dependen de el o ella abandonaron el servicio es: {count_filter}')
count_filter.plot(kind="bar")
plt.title("Cuantas personas que tienen personas que dependen de el o ella abandonaron el servicio")
plt.show()

filter_dependents = df[df['Dependents'] == "No"]
count_filter = filter_dependents["Churn"].value_counts()
print(f'Donde el número de personas que no tienen personas que dependen de el o ella abandonaron el servicio es: {count_filter}')
count_filter.plot(kind="bar")
plt.title("Cuantas personas que no tienen personas que dependen de el o ella abandonaron el servicio")
plt.show()


print(df.columns)
df.drop('customerID',axis=1, inplace=True)

df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

df = pd.get_dummies(df, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(df.drop('Churn', axis=1), df['Churn'], test_size=0.2, random_state=42)
print(X_train.shape, y_train.shape)
print(X_test.shape, y_test.shape)
print(X_train.columns)
print(X_test.columns)
print(X_train.head())
print(X_test.head())

clf = DecisionTreeClassifier(random_state=42)

clf.fit(X_train, y_train)
print(clf.score(X_test, y_test))

y_pred = clf.predict(X_test)

print("Reporte de clasificacion")
print(classification_report(y_test, y_pred))

print("Matriz de confusion")
mc = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=mc, display_labels=['No abandono', 'Si abandono'])

disp.plot()
plt.show()