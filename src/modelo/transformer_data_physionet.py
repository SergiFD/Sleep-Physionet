import pandas as pd
import glob
import os

def procesar_lote_completo(directorio_entrada):
    patron = os.path.join(directorio_entrada, "S*_whole_df.csv")
    archivos = glob.glob(patron)
    
    if not archivos:
        print(f"No se encontraron archivos en: {directorio_entrada}")
        return

    # 2. Crear carpeta de salida para no mezclar con los originales
    directorio_salida = os.path.join(directorio_entrada, "procesados_reducidos")
    if not os.path.exists(directorio_salida):
        os.makedirs(directorio_salida)

    print(f"Se encontraron {len(archivos)} archivos. Iniciando procesamiento...")

    for ruta_archivo in archivos:
        nombre_archivo = os.path.basename(ruta_archivo)
        ruta_salida = os.path.join(directorio_salida, nombre_archivo.replace(".csv", "_reducido.csv"))
        
        try:
            df = pd.read_csv(ruta_archivo, on_bad_lines='skip', low_memory=False)
            
            if 'MEDICAL_HISTORY' in df.columns:
                df = df.rename(columns={'MEDICAL_HISTORY': 'Medical History'})
            
            columnas_deseadas = ['TIMESTAMP', 'EDA', 'Sleep_Stage', 'HR']
            columnas_existentes = [col for col in columnas_deseadas if col in df.columns]
            df_filtrado = df[columnas_existentes]
            
            # Downsampling (Cada 256 filas = 1 dato cada 4 segundos si el origen es 64Hz)
            df_reducido = df_filtrado.iloc[::256, :]
            
            df_reducido.to_csv(ruta_salida, index=False)
            print(f"✅ Procesado: {nombre_archivo} -> {os.path.basename(ruta_salida)}")
            
        except Exception as e:
            print(f"❌ Error procesando {nombre_archivo}: {e}")


ruta_data = r'../data/DataSet_Sleep_2.1.0.64Hz'
procesar_lote_completo(ruta_data)