import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt


# 1. Rutas Relativas (Ajustadas a tu estructura de carpetas)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ruta_participant = os.path.join(BASE_DIR, "data", "info_participant", "participant_info.csv")
carpeta_sensores = os.path.join(BASE_DIR, "data", "DataSet_Sleep_2.1.0.64Hz_reduc")

# Crear carpeta results si no existe
results_dir = os.path.join(BASE_DIR, "results")
os.makedirs(results_dir, exist_ok=True)


# 2. Cargar información clínica base
df_info = pd.read_csv(ruta_participant)
datos_poblacion = []

print(f"Procesando {len(df_info)} pacientes con la lógica del Notebook...")

# 3. Bucle de Consolidación
for index, row in df_info.iterrows():
    sid = row['SID']
    archivo_paciente = os.path.join(carpeta_sensores, f"{sid}_whole_df_reducido.csv")
    
    if os.path.exists(archivo_paciente):

        # CARGA Y LIMPIEZA INICIAL
        df_p = pd.read_csv(archivo_paciente)
        
        # Eliminar 'Unnamed: 0' si existe
        if 'Unnamed: 0' in df_p.columns:
            df_p.drop('Unnamed: 0', axis=1, inplace=True)
        
        # Sanitizar nombres de columnas
        df_p.columns = df_p.columns.str.strip()
        
        # Eliminar filas donde Sleep_Stage sea 'P'
        if "Sleep_Stage" in df_p.columns:
            df_p = df_p[df_p["Sleep_Stage"] != "P"]
            
    
            # 1. Tiempo Total Dormido
            total_epocas = len(df_p)
            duracion_sueno_horas = (total_epocas * 30) / 3600
            
            # 2. Veces Despierto (Contar transiciones a 'W')
            etapas = df_p["Sleep_Stage"].tolist()
            total_despertares = 0
            n = len(etapas)
            i = 1
            while i < n:
                if etapas[i] == "W" and etapas[i-1] != "W":
                    total_despertares += 1
                i += 1
            
            # Limpiar SaO2: quitar '%' y convertir a float
            saO2_limpio = str(row['Mean_SaO2']).replace('%', '').strip()
            try:
                saO2_val = float(saO2_limpio)
            except ValueError:
                saO2_val = np.nan

            # Guardar en la lista maestra
            datos_poblacion.append({
                'SID': sid,
                'AGE': row['AGE'],
                'BMI': row['BMI'],
                'AHI': row['AHI'],
                'Arousal_Index': row['Arousal Index'],
                'Mean_SaO2': saO2_val,
                'Tiempo_Total_Dormido': duracion_sueno_horas,
                'Veces_Despierto': total_despertares
            })

# 4. Creación del DataFrame Maestro y Variable Objetivo
df_final = pd.DataFrame(datos_poblacion).dropna()

df_final['Sleep_Quality'] = df_final['AHI'].apply(
    lambda x: 0 if x < 5 else (1 if x <= 15 else 2)
)

# 5. Entrenamiento del Modelo
features = ['AGE', 'BMI', 'Arousal_Index', 'Mean_SaO2', 'Tiempo_Total_Dormido', 'Veces_Despierto']
X = df_final[features]
y = df_final['Sleep_Quality']

# Escalado
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# División y Fit
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)

model = LogisticRegression(solver="lbfgs", max_iter=1000)
model.fit(X_train, y_train)

# 6. Evaluación
y_pred = model.predict(X_test)
print(f"\nResultados con N={len(df_final)} pacientes:")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Sano', 'Medio', 'No Sano']))



# Odds Ratio práctico
odds_ratios = np.exp(model.coef_)

for i, clase in enumerate(model.classes_):
    print(f"\nClase {clase} vs clase base:")
    for var, or_val in zip(features, odds_ratios[i]):
        print(f"{var}: OR = {or_val:.2f}")
odds_df = pd.DataFrame(odds_ratios, columns=features, index=model.classes_)
odds_df.to_csv(os.path.join(results_dir, "odds_ratios.csv"))

# Matriz de Confusión
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Sano','Medio','No Sano'])
disp.plot(cmap=plt.cm.Blues)
plt.title("Matriz de Confusión")
plt.savefig(os.path.join(results_dir, "matriz_confusion.png"))
plt.show()

cm_df = pd.DataFrame(cm, index=['Sano','Medio','No Sano'], columns=['Sano','Medio','No Sano'])
cm_df.to_csv(os.path.join(results_dir, "matriz_confusion.csv"))

# Métricas Multiclase

from sklearn.metrics import precision_score, recall_score, f1_score

# Accuracy global
acc = accuracy_score(y_test, y_pred)

# Precision, Recall y F1 por clase
precision = precision_score(y_test, y_pred, average=None)
recall = recall_score(y_test, y_pred, average=None)
f1 = f1_score(y_test, y_pred, average=None)

print(f"Accuracy: {acc:.2f}")
for i, clase in enumerate(['Sano','Medio','No Sano']):
    print(f"{clase} → Precision: {precision[i]:.2f}, Recall: {recall[i]:.2f}, F1: {f1[i]:.2f}")


#ROC y AUC multiclase

from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc

# Binarizar y
y_test_bin = label_binarize(y_test, classes=[0,1,2])

y_prob = model.predict_proba(X_test)

for i, clase in enumerate(['Sano','Medio','No Sano']):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{clase} (AUC = {roc_auc:.2f})")

plt.plot([0,1],[0,1],'k--')
plt.xlabel("FPR")
plt.ylabel("TPR")
plt.title("ROC Multiclase")
plt.legend()
plt.savefig(os.path.join(results_dir, "roc_multiclase.png"))
plt.show()


#PCA para visualizar separación entre clases

from sklearn.decomposition import PCA

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(8,6))
for clase, color in zip([0,1,2], ['green','orange','red']):
    plt.scatter(X_pca[y==clase,0], X_pca[y==clase,1], label=['Sano','Medio','No Sano'][clase], alpha=0.7)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA - Separación de clases")
plt.legend()
plt.savefig(os.path.join(results_dir, "pca_separacion.png"))
plt.show()



