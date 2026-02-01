import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import glob

# Configuración de rutas
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Cambia esta ruta a tu carpeta donde están los archivos ya procesados a 0.25Hz
DATA_DIR = os.path.join(BASE_DIR, "procesados_reducidos") 
RESULTS_PATH = os.path.join(BASE_DIR, "results_sleep")

os.makedirs(RESULTS_PATH, exist_ok=True)

def save_plot(name):
    path = os.path.join(RESULTS_PATH, f"{name}.png")
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Gráfica guardada: {path}")

def ejecutar_eda_sujeto(ruta_archivo):
    nombre_sujeto = os.path.basename(ruta_archivo).split('_')[0]
    df = pd.read_csv(ruta_archivo)
    
    # 1. Limpieza rápida: Eliminar la fase 'P' (Preparation) si existe, ya que no es sueño real
    df = df[df['Sleep_Stage'] != 'P']
    
    # Ordenar las fases del sueño para que las gráficas tengan sentido clínico
    orden_sueno = ['W', 'N1', 'N2', 'N3', 'R']
    df['Sleep_Stage'] = pd.Categorical(df['Sleep_Stage'], categories=orden_sueno, ordered=True)

    print(f"--- Análisis de {nombre_sujeto} ---")
    print(df.describe())

    # GRÁFICA 1: Evolución temporal de señales (Hipnograma + Señales)
    fig, ax1 = plt.subplots(figsize=(15, 8))
    
    # Eje para HR
    ax1.plot(df['TIMESTAMP'], df['HR'], color='red', alpha=0.6, label='Frecuencia Cardíaca (HR)')
    ax1.set_xlabel('Tiempo (s)')
    ax1.set_ylabel('HR (bpm)', color='red')
    
    # Eje para EDA
    ax2 = ax1.twinx()
    ax2.plot(df['TIMESTAMP'], df['EDA'], color='blue', alpha=0.4, label='Actividad Electrodérmica (EDA)')
    ax2.set_ylabel('EDA (µS)', color='blue')
    
    plt.title(f"Señales Fisiológicas durante la noche - {nombre_sujeto}")
    save_plot(f"{nombre_sujeto}_time_series")

    # GRÁFICA 2: Boxplots de HR por Etapa de Sueño
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x='Sleep_Stage', y='HR', palette="RdYlGn")
    plt.title(f"Distribución de Frecuencia Cardíaca por Etapa - {nombre_sujeto}")
    save_plot(f"{nombre_sujeto}_HR_per_stage")

    # GRÁFICA 3: Relación EDA vs HR (Scatter plot con hue por etapa)
    plt.figure(figsize=(10, 8))
    sns.scatterplot(data=df, x='HR', y='EDA', hue='Sleep_Stage', alpha=0.5)
    plt.title(f"Correlación HR vs EDA por Fase de Sueño - {nombre_sujeto}")
    save_plot(f"{nombre_sujeto}_scatter_correlation")

    # GRÁFICA 4: Distribución del tiempo en cada fase (Countplot)
    plt.figure(figsize=(8, 6))
    sns.countplot(data=df, x='Sleep_Stage', palette="viridis")
    plt.title(f"Cantidad de registros por Fase de Sueño - {nombre_sujeto}")
    save_plot(f"{nombre_sujeto}_stage_count")

# Ejecución para el primer archivo encontrado
archivos = glob.glob(os.path.join(DATA_DIR, "*.csv"))
if archivos:
    ejecutar_eda_sujeto(archivos[0]) # Analiza el primero para probar