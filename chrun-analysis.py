from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
import pandas as pd
import numpy as np

#leer datos (archivo usa punto y coma como separador)
df = pd.read_csv("churn-analysis.csv", sep=';')

#diagnóstico rápido de columnas
# eliminar espacios en blanco accidentales en los nombres de columna
df.columns = df.columns.str.strip()
print("Columns:", df.columns.tolist())

#eliminar columnas irrelevantes para el análisis
df_clean = df.drop(columns=[
    "phone number",
    "total day charge",
    "total eve charge",
    "total night charge",
    "total intl charge"
])
print(df_clean)
#si sigue sin existir, mostrar columnas y abortar con mensaje claro
if 'churn' not in df_clean.columns:
    print("ERROR: 'churn' column not found. Available columns:", df_clean.columns.tolist())
    raise KeyError("Column 'churn' not found in dataframe after stripping column names")

#normalizar columna 'churn' (convierte 'True'/'False' en booleanos si vienen como strings)
df_clean['churn'] = df_clean['churn'].astype(str).str.strip().map({'True': True, 'False': False}).fillna(df_clean['churn'])

#Ver si hay valores nulos
print(df_clean.isnull().sum())

#Análisis exploratorio de datos
print(df_clean.describe())
print(df_clean.head())
print(df_clean.info())
print(df_clean['churn'].value_counts())
#Distribución de la variable objetivo
import matplotlib.pyplot as plt   
plt.figure(figsize=(6,4))
df_clean['churn'].value_counts().plot(kind='bar')     
plt.title('Churn Distribution')
plt.xlabel('Churn')                          

#Distribución de las otras variables    
num_cols = df_clean.select_dtypes(include=['float64', 'int64']).columns.tolist()
for col in num_cols:
    plt.figure(figsize=(6,4))
    df_clean[col].hist(bins=30)
    plt.title(f'Distribution of {col}')
    plt.xlabel(col)
    plt.ylabel('Frequency')

#Convertir variables categóricas a numéricas
cat_cols = df_clean.select_dtypes(include=['object']).columns.tolist()    
for col in cat_cols:
    df_clean[col] = df_clean[col].astype('category').cat.codes      
print(df_clean.head())       
#Evaluación de correlación
corr_matrix = df_clean.corr()     
print(corr_matrix['churn'].sort_values(ascending=False))
#matriz de correlación
import seaborn as sns   
plt.figure(figsize=(14, 10)) 
sns.heatmap(
    corr_matrix,
    cmap="coolwarm",
    center=0,
     fmt=".2f", 
    annot=True  
)
df_clean = df_clean.drop(columns=["number vmail messages"])

#Actualizar lista de columnas numéricas
num_cols = df_clean.select_dtypes(include=['float64', 'int64']).columns.tolist()
print(num_cols)
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.title("Matriz de correlación – Churn")
plt.tight_layout()
plt.show()

#Caja de bigotes para variables numéricas
for col in num_cols:
    plt.figure(figsize=(6,4))
    sns.boxplot(x=df_clean[col])
    plt.title(f'Boxplot of {col}') 
    plt.show()
#Regla IQR para detección de outliers
def outlier_iqr(data, column):
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = data[(data[column] < lower_bound) | (data[column] > upper_bound)]
    return outliers 

for col in num_cols:
    outliers = outlier_iqr(df_clean, col)
    print(f'Outliers in {col}:\n', outliers)           
    
#Normalización de datos df_clean
from sklearn.preprocessing import StandardScaler
num_cols2 = df_clean.select_dtypes(include=['float64', 'int64']).columns.tolist()
scaler = StandardScaler()
df_clean[num_cols2] = scaler.fit_transform(df_clean[num_cols2]) 
print(df_clean.head())
#Transformar variable churn
df_clean["churn"] = df_clean["churn"].map({True: 1, False: 0})
print(df_clean.head())

# División de datos
X = df_clean.drop('churn', axis=1)
y = df_clean['churn'] 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)   
print("X_test shape:", X_test.shape) 
print("y_train distribution:\n", y_train.value_counts())
print("y_test distribution:\n", y_test.value_counts())  
print(X_train)
print(df.head())
df[['total day minutes', 'total day charge']].corr()

#Gráfico scatterplott matriz de dispersión de todas las variables numéricas 
sns.pairplot(
    df,
    diag_kind="kde",
    corner=True,              # elimina duplicados
    plot_kws={
        "alpha": 0.5,
        "s": 30,
        "edgecolor": "none"
    }
)

#Modelo lógistico penalización L2 es con ridge por Outliers
from sklearn.linear_model import LogisticRegression
model = LogisticRegression( penalty='l2',
    solver='liblinear',
    class_weight='balanced',  
    max_iter=1000,
    random_state=42)   
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Predicciones:", y_pred)
#Evaluación del modelo
accuracy = accuracy_score(y_test, y_pred) 
print("Accuracy:", accuracy)
f1 = f1_score(y_test, y_pred)
print("F1 Score:", f1)
precision = precision_score(y_test, y_pred)
print("Precision:", precision)
recall = recall_score(y_test, y_pred)     
print("Recall:", recall)
roc_auc = roc_auc_score(y_test, y_pred)
print("ROC AUC:", roc_auc)
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

#Vamos a ver overfitting en el modelo anterior
from sklearn.metrics import classification_report
print("TRAIN")
print(classification_report(y_train, model.predict(X_train)))
print("TEST")
print(classification_report(y_test, y_pred))       

#curva ROC para modelo logístico
from sklearn.metrics import roc_curve, auc
fpr, tpr, thresholds = roc_curve(y_test, model.predict_proba(X_test)[:,1])
roc_auc = auc(fpr, tpr) 
plt.figure()
plt.title('ROC Curve - Logistic Regression')
plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])      
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')   

#Ahora vamos a hacer un random forest
from sklearn.ensemble import RandomForestClassifier
rf_model = RandomForestClassifier( 
    n_estimators=200,
    max_depth=8,
    min_samples_split=5,
    min_samples_leaf=10,
    class_weight='balanced',
    random_state=42
)   
rf_model.fit(X_train, y_train)
y_rf_pred = rf_model.predict(X_test)

print("Random Forest Predictions:", y_rf_pred)
#Evaluación del modelo Random Forest    
rf_accuracy = accuracy_score(y_test, y_rf_pred) 
print("Random Forest Accuracy:", rf_accuracy)
rf_f1 = f1_score(y_test, y_rf_pred) 
print("Random Forest F1 Score:", rf_f1)
rf_precision = precision_score(y_test, y_rf_pred)

print("Random Forest Precision:", rf_precision)
rf_recall = recall_score(y_test, y_rf_pred)
print("Random Forest Recall:", rf_recall)
rf_roc_auc = roc_auc_score(y_test, y_rf_pred) 
print("Random Forest ROC AUC:", rf_roc_auc)
cm = confusion_matrix(y_test, y_rf_pred)
print("Confusion Matrix:\n", cm)
#curva ROC
fpr, tpr, thresholds = roc_curve(y_test, rf_model.predict_proba(X_test)[:,1])
roc_auc = auc(fpr, tpr) 
plt.figure()
plt.title('ROC Curve - Random Forest Classifier')   
plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])  
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')      

#Vamos a ver overfitting del random forest
print("TRAIN")
print(classification_report(y_train, rf_model.predict(X_train)))
print("TEST")
print(classification_report(y_test, y_rf_pred))

#vamos a realizar un árbol de decisiones
from sklearn.tree import DecisionTreeClassifier
dt_model = DecisionTreeClassifier(class_weight='balanced',
    max_depth=8,
    min_samples_split=20,
    min_samples_leaf=10,
    random_state=42
)   
dt_model.fit(X_train, y_train)
y_dt_pred = dt_model.predict(X_test)
print("Decision Tree Predictions:", y_dt_pred)
#Evaluación del modelo Decision Tree    
dt_accuracy = accuracy_score(y_test, y_dt_pred)
print("Decision Tree Accuracy:", dt_accuracy)
dt_f1 = f1_score(y_test, y_dt_pred)     
print("Decision Tree F1 Score:", dt_f1)
dt_precision = precision_score(y_test, y_dt_pred)
print("Decision Tree Precision:", dt_precision)
dt_recall = recall_score(y_test, y_dt_pred)
print("Decision Tree Recall:", dt_recall)
dt_roc_auc = roc_auc_score(y_test, y_dt_pred)   
print("Decision Tree ROC AUC:", dt_roc_auc) 
cm = confusion_matrix(y_test, y_dt_pred)
print("Confusion Matrix:\n", cm)

#curva ROC
fpr, tpr, thresholds = roc_curve(y_test, dt_model.predict_proba(X_test)[:,1])
roc_auc = auc(fpr, tpr) 
plt.figure()
plt.title('ROC Curve - Decision Tree Classifier')
plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])      
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')  

#Vamos a ver overfitting en el árbol de decisiones
print("TRAIN")
print(classification_report(y_train, dt_model.predict(X_train)))
print("TEST")
print(classification_report(y_test, y_dt_pred))       

#Análisis de datos con churn 1
df_clean2 = df.drop(columns=[
    "phone number",
    "total day charge",
    "total eve charge",
    "total night charge",
    "total intl charge"
])
df_churned = df_clean2[df_clean2['churn'] == 1]
print("Churned Customers Data:\n", df_churned.describe())  
#Graficos de distribución para clientes que abandonaron
for col in num_cols:
    plt.figure(figsize=(6,4))
    df_churned[col].hist(bins=30)
    plt.title(f'Distribution of {col} for Churned Customers')
    plt.xlabel(col)
    plt.ylabel('Frequency')
#matriz de correlación para clientes que abandonaron
corr_matrix_churned = df_churned.corr()     
    
#Análisis datos con churn 0
df_non_churned = df_clean2[df_clean2['churn'] == 0]
print("Non-Churned Customers Data:\n", df_non_churned.describe())   
#Graficos de distribución para clientes que no abandonaron
for col in num_cols:        
    plt.figure(figsize=(6,4))
    df_non_churned[col].hist(bins=30)
    plt.title(f'Distribution of {col} for Non-Churned Customers')
    plt.xlabel(col)
    plt.ylabel('Frequency')    
    
#Gráfico customer service calls de churn vs non-churn porcentaje en linea y
plt.figure(figsize=(8,6))

# Calcular proporciones por número de llamadas y churn
df_percent = (
    df_clean2.groupby(['customer service calls', 'churn'])
    .size()
    .unstack(fill_value=0)
)

# Convertir a porcentaje fila a fila
df_percent = df_percent.div(df_percent.sum(axis=1), axis=0)

# Resetear índice para graficar con seaborn
df_percent = df_percent.reset_index()

# Convertir columnas para usar en hue
df_percent.columns = ['customer service calls', 'No Churn', 'Churn']

# Gráfico
plt.figure(figsize=(10,6))
df_percent.set_index('customer service calls')[['No Churn', 'Churn']] \
    .plot(kind='bar', stacked=True, figsize=(10,6), colormap='coolwarm')

plt.ylabel('Porcentaje')
plt.xlabel('Número de llamadas a Servicio al Cliente')
plt.title('Proporción de Churn según número de llamadas a mesa de ayuda')
plt.legend(title='Churn')
plt.ylim(0, 1)
plt.grid(axis='y', linestyle='--', alpha=0.4)
plt.show()