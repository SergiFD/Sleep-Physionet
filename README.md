Sleep EDA - PhysioNet DREAMT Dataset
Este proyecto realiza un Análisis Exploratorio de Datos (EDA) avanzado sobre señales fisiológicas (HR, EDA) y su relación con las fases del sueño, utilizando datos del dataset DREAMT (versión 2.1.0).

👤 Autor
Sergi

📌 ¿Qué hace este proyecto?
El script procesa los archivos .csv de alta resolución (64Hz) transformándolos para un análisis eficiente y genera visualizaciones clínicas.

Limpieza y Transformación:

Filtra columnas esenciales: TIMESTAMP, EDA, Sleep_Stage, HR.

Downsampling: Reduce la frecuencia de 64Hz a 0.25Hz (1 muestra cada 4 segundos) para mejorar el rendimiento.

Filtrado Clínico: Elimina la fase 'P' (Preparation) para evitar ruido de la colocación de electrodos.

Análisis Estadístico:

Muestra estadísticas descriptivas de HR y EDA por cada fase del sueño.

Visualizaciones Generadas:

Time Series: Evolución temporal de HR y EDA durante toda la noche.

Boxplots: Comparativa de la frecuencia cardíaca entre fases (W, N1, N2, N3, R).

Scatter Plots: Correlación entre la sudoración (EDA) y el pulso (HR) según la profundidad del sueño.

Countplots: Distribución del tiempo total pasado en cada etapa.

▶️ Cómo usarlo
Descarga de Datos: Utiliza el comando wget.exe proporcionado en las instrucciones de PowerShell para obtener los archivos de PhysioNet.

Instalación de dependencias:

Bash

pip install pandas matplotlib seaborn
Procesamiento: Ejecuta el script de transformación para generar los archivos reducidos en la carpeta procesados_reducidos/.

Ejecución del EDA:

Bash

python Sleep_EDA_Analysis.py
📄 Notas Técnicas
Los gráficos se guardan automáticamente en la carpeta results/.

Se utiliza una escala de colores categórica para diferenciar claramente entre el sueño ligero (N1), profundo (N3) y REM.