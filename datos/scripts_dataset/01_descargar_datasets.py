"""
01_descargar_datasets.py — Descarga UCF-Crime y ShanghaiTech.

UCF-Crime:      Dataset de vigilancia real con crímenes etiquetados.
                Mapeo a AEGIS: Robbery→arrebato, Stealing→manipulacion, Normal→normal
ShanghaiTech:   Dataset de anomalías en campus.
                Mapeo a AEGIS: Running→huida, Normal→normal

Uso:
    python datos/scripts_dataset/01_descargar_datasets.py

NOTA: UCF-Crime requiere solicitud en el sitio oficial antes de descargar.
URL: https://www.crcv.ucf.edu/projects/real-world/
"""
import os
import sys
import urllib.request
import zipfile
from pathlib import Path


# ── Directorios de destino ────────────────────────────────────────────
DIR_DESCARGA = Path("datos/raw")
DIR_UCF      = DIR_DESCARGA / "UCF-Crime"
DIR_SHANGHAI = DIR_DESCARGA / "ShanghaiTech"

DIR_DESCARGA.mkdir(parents=True, exist_ok=True)


# ════════════════════════════════════════════════════════════════════════
def barra_progreso(cuenta, total, tamanio):
    porcentaje = cuenta * 100 // total
    mb = (cuenta * tamanio) / (1024 * 1024)
    print(f"\r  Descargando: {porcentaje}% ({mb:.1f} MB)", end="", flush=True)


def descargar(url: str, destino: Path, nombre: str) -> bool:
    """Descarga un archivo con barra de progreso."""
    if destino.exists():
        print(f"  ✓ Ya existe: {destino.name}")
        return True
    print(f"  Descargando {nombre}...")
    try:
        urllib.request.urlretrieve(url, destino, barra_progreso)
        print(f"\n  ✓ Descargado: {destino.name}")
        return True
    except Exception as e:
        print(f"\n  ❌ Error: {e}")
        return False


# ════════════════════════════════════════════════════════════════════════
def instrucciones_ucf_crime():
    """UCF-Crime requiere registro — muestra instrucciones."""
    print("""
  ╔══════════════════════════════════════════════════════════════╗
  ║              UCF-Crime Dataset — Instrucciones              ║
  ╚══════════════════════════════════════════════════════════════╝

  UCF-Crime es un dataset de investigación que requiere registro.

  PASOS:
  1. Ve a: https://www.crcv.ucf.edu/projects/real-world/
  2. Rellena el formulario de solicitud de acceso
  3. Recibirás un email con los links de descarga (~25 GB total)

  ALTERNATIVA MÁS RÁPIDA — Solo las clases relevantes para AEGIS:
  Busca en Kaggle: "UCF Crime Dataset"
  → https://www.kaggle.com/datasets/odins0n/ucf-crime-dataset
  (Kaggle requiere cuenta gratuita, sin formulario)

  Clases a descargar (no necesitas todo el dataset):
  ✓ Robbery/    → mapea a AEGIS: arrebato
  ✓ Stealing/   → mapea a AEGIS: manipulacion
  ✓ Normal/     → mapea a AEGIS: normal

  Una vez descargado, coloca las carpetas en:
    datos/raw/UCF-Crime/Robbery/
    datos/raw/UCF-Crime/Stealing/
    datos/raw/UCF-Crime/Normal/

  Luego ejecuta: python datos/scripts_dataset/02_segmentar_videos.py
""")


def descargar_shanghaitech():
    """
    ShanghaiTech Campus Dataset.
    Disponible públicamente sin registro.
    """
    print("\n  ShanghaiTech Campus Dataset")
    print("  " + "─"*50)

    DIR_SHANGHAI.mkdir(parents=True, exist_ok=True)

    # El dataset está disponible en varias mirrors
    urls = [
        "https://github.com/desenzhou/ShanghaiTechDataset",  # Repositorio oficial
        # Mirror alternativo (si el oficial está caído):
        # "https://drive.google.com/file/d/1rhkvDOaFEaXKGFuGFPFjBiuTV6E5JqoA"
    ]

    print(f"""
  ShanghaiTech Dataset:
  URL oficial: https://github.com/desenzhou/ShanghaiTechDataset

  Descarga manual:
  1. Ve al repositorio
  2. Descarga 'training_videos.zip' y 'testing_videos.zip'
  3. Coloca los videos en: datos/raw/ShanghaiTech/

  Clases relevantes para AEGIS:
  ✓ Videos con personas corriendo → huida
  ✓ Videos normales              → normal
""")

    # Intentar descarga automática desde mirror público
    url_mirror = "http://101.32.75.151:8181/dataset/shanghaitech.zip"
    archivo    = DIR_DESCARGA / "shanghaitech.zip"

    if not archivo.exists():
        print("  Intentando descarga automática...")
        try:
            urllib.request.urlretrieve(url_mirror, archivo, barra_progreso)
            print(f"\n  ✓ Descargado")
            with zipfile.ZipFile(archivo, 'r') as zf:
                zf.extractall(DIR_SHANGHAI)
            print(f"  ✓ Extraído en {DIR_SHANGHAI}")
        except Exception:
            print(f"\n  Descarga automática no disponible — usa la descarga manual.")
    else:
        print(f"  ✓ Ya existe: {archivo.name}")


# ════════════════════════════════════════════════════════════════════════
def descargar_videos_cc():
    """
    Descarga videos con licencia Creative Commons de fuentes legales.
    Alternativa legal a YouTube scraping.
    """
    print("""
  ╔══════════════════════════════════════════════════════════════╗
  ║         Videos Creative Commons — Alternativa Legal         ║
  ╚══════════════════════════════════════════════════════════════╝

  FUENTES LEGALES (sin problemas de ToS):

  1. Internet Archive — footage de noticias y documentales
     https://archive.org/search?query=robbery+surveillance&mediatype=movies

  2. Pexels — videos CC0 de personas caminando, corriendo
     https://www.pexels.com/search/videos/running/
     https://www.pexels.com/search/videos/crowd/

  3. Pixabay — similar a Pexels, todo CC0
     https://pixabay.com/videos/search/surveillance/

  4. Wikimedia Commons — footage de dominio público
     https://commons.wikimedia.org/wiki/Category:Surveillance_videos

  5. Kaggle Datasets — colecciones ya curadas para seguridad
     Buscar: "cctv robbery dataset", "surveillance anomaly"

  BÚSQUEDAS RECOMENDADAS para cada clase AEGIS:
  acecho:       "surveillance stalking caught camera"
  manipulacion: "pickpocket caught on camera site:archive.org"
  arrebato:     "phone snatching cctv footage"
  huida:        "suspect running surveillance video"
  normal:       "street crowd walking cctv"
""")


# ════════════════════════════════════════════════════════════════════════
def main():
    print("\n" + "═"*62)
    print("  AEGIS — Descarga de Datasets de Entrenamiento")
    print("═"*62)

    print("\n[1/3] UCF-Crime Dataset (instrucciones de registro)...")
    instrucciones_ucf_crime()

    print("\n[2/3] ShanghaiTech Dataset...")
    descargar_shanghaitech()

    print("\n[3/3] Fuentes de videos con licencia libre...")
    descargar_videos_cc()

    print("\n" + "═"*62)
    print("  RESUMEN — Próximos pasos")
    print("═"*62)
    print("""
  1. Obtén UCF-Crime (Kaggle o formulario oficial)
  2. Coloca los videos en datos/raw/
  3. Ejecuta el pipeline de segmentación:
       python datos/scripts_dataset/02_segmentar_videos.py
  4. Revisa y limpia con CVAT:
       python datos/scripts_dataset/03_setup_cvat.py
  5. Integra al dataset AEGIS:
       python datos/scripts_dataset/04_integrar_dataset.py
  6. Reentrenar:
       python entrenar_rlcnn.py
""")


if __name__ == "__main__":
    main()
