"""
00b_ucf_kaggle_a_videos.py — Convierte la versión Kaggle de UCF-Crime en videos.

PROBLEMA ESPECÍFICO DE ESTA VERSIÓN:
La versión de Kaggle NO tiene carpetas por video. Todos los frames están
sueltos dentro de la carpeta de cada clase, con el ID del video en el nombre:

    archive/Test/Stealing/
        Stealing019_x264_10.png     ← video Stealing019, frame 10
        Stealing019_x264_11.png
        Stealing022_x264_5.png      ← video Stealing022, frame 5
        ...

Este script AGRUPA los frames por su prefijo (Stealing019_x264) y
genera un video .mp4 por cada grupo, ya organizado en las clases de AEGIS:

    UCF Robbery     → arrebato
    UCF Stealing    → manipulacion
    UCF Shoplifting → manipulacion
    UCF Normal      → normal

USO:
    python datos/scripts_dataset/00b_ucf_kaggle_a_videos.py --entrada "C:/Users/ASUS/Videos/VideosParaAegis/archive"

    # El script procesa Train/ y Test/ automáticamente si existen.
"""
import argparse
import re
import cv2
from pathlib import Path
from collections import defaultdict

try:
    from tqdm import tqdm
    TQDM = True
except ImportError:
    TQDM = False


EXT_IMAGEN = {".png", ".jpg", ".jpeg"}

# ── Mapeo de clases UCF → AEGIS ───────────────────────────────────────
# Solo se procesan las clases relevantes; el resto de UCF se ignora.
MAPEO_UCF_AEGIS = {
    "Robbery":     "arrebato",
    "Stealing":    "manipulacion",
    "Shoplifting": "manipulacion",
    "Burglary":    "manipulacion",
    "Normal":      "normal",
    # UCF también trae: Abuse, Arrest, Arson, Assault, Explosion,
    # Fighting, RoadAccidents, Shooting, Vandalism → no aplican a AEGIS
    "Assault":     "arrebato",   # agresión física directa — opcional
}

# El dataset de Kaggle usa ~30fps en los videos originales,
# pero extrae 1 de cada N frames. FPS de salida razonable:
FPS_SALIDA = 10


# ════════════════════════════════════════════════════════════════════════
def separar_id_y_frame(nombre: str) -> tuple[str, int] | None:
    """
    'Stealing019_x264_10' → ('Stealing019_x264', 10)

    El patrón de Kaggle es: {Clase}{NNN}_x264_{frame}
    """
    m = re.match(r"^(.*_x264)_(\d+)$", nombre)
    if m:
        return m.group(1), int(m.group(2))
    # Fallback: último número = frame, el resto = ID
    m = re.match(r"^(.*?)_?(\d+)$", nombre)
    if m:
        return m.group(1), int(m.group(2))
    return None


def agrupar_frames(carpeta_clase: Path) -> dict[str, list[tuple[int, Path]]]:
    """
    Agrupa todos los frames sueltos de la carpeta por su video de origen.

    Returns:
        { 'Stealing019_x264': [(10, ruta), (11, ruta), ...], ... }
    """
    grupos: dict[str, list[tuple[int, Path]]] = defaultdict(list)

    for archivo in carpeta_clase.iterdir():
        if not archivo.is_file() or archivo.suffix.lower() not in EXT_IMAGEN:
            continue
        resultado = separar_id_y_frame(archivo.stem)
        if resultado:
            video_id, num_frame = resultado
            grupos[video_id].append((num_frame, archivo))

    # Ordenar cada grupo por número de frame
    for video_id in grupos:
        grupos[video_id].sort(key=lambda x: x[0])

    return dict(grupos)


def coser_video(frames: list[tuple[int, Path]], ruta_salida: Path,
                fps: int = FPS_SALIDA) -> dict:
    """Convierte una lista ordenada de frames en un video .mp4."""
    if len(frames) < 8:   # mínimo para que el RLCNN pueda extraer 8 frames
        return {"error": f"solo {len(frames)} frames"}

    primer = cv2.imread(str(frames[0][1]))
    if primer is None:
        return {"error": "frame ilegible"}
    alto, ancho = primer.shape[:2]

    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(ruta_salida), cv2.VideoWriter_fourcc(*"mp4v"), fps, (ancho, alto))

    if not writer.isOpened():
        return {"error": "no se pudo crear el video"}

    escritos = 0
    for _, ruta_frame in frames:
        img = cv2.imread(str(ruta_frame))
        if img is None:
            continue
        if img.shape[:2] != (alto, ancho):
            img = cv2.resize(img, (ancho, alto))
        writer.write(img)
        escritos += 1

    writer.release()
    return {"n_frames": escritos, "duracion": round(escritos / fps, 1)}


# ════════════════════════════════════════════════════════════════════════
def procesar_split(dir_split: Path, dir_salida: Path) -> dict[str, int]:
    """
    Procesa una carpeta Train/ o Test/ de UCF-Kaggle.
    Devuelve el conteo de videos generados por clase AEGIS.
    """
    conteo: dict[str, int] = defaultdict(int)

    for carpeta_clase in sorted(dir_split.iterdir()):
        if not carpeta_clase.is_dir():
            continue

        clase_ucf = carpeta_clase.name
        # Normal en Kaggle a veces se llama NormalVideos o Normal_Videos
        clase_normalizada = "Normal" if "normal" in clase_ucf.lower() else clase_ucf

        clase_aegis = MAPEO_UCF_AEGIS.get(clase_normalizada)
        if clase_aegis is None:
            print(f"  ⏭  Omitiendo clase UCF no relevante: {clase_ucf}")
            continue

        print(f"\n  📁 {clase_ucf} → AEGIS: {clase_aegis}")
        grupos = agrupar_frames(carpeta_clase)
        print(f"     {len(grupos)} videos detectados en los frames sueltos")

        iterador = tqdm(grupos.items(), desc=f"     Cosiendo") if TQDM else grupos.items()

        for video_id, frames in iterador:
            ruta_video = dir_salida / clase_aegis / f"ucf_{video_id}.mp4"
            if ruta_video.exists():
                conteo[clase_aegis] += 1
                continue
            resultado = coser_video(frames, ruta_video)
            if "error" not in resultado:
                conteo[clase_aegis] += 1
            elif not TQDM:
                print(f"     ⚠️  {video_id}: {resultado['error']}")

    return dict(conteo)


# ════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="Convierte UCF-Crime (versión Kaggle, frames sueltos) en videos")
    parser.add_argument("--entrada", type=str, required=True,
                        help='Carpeta archive/ de Kaggle (contiene Train/ y Test/)')
    parser.add_argument("--salida", type=str, default="datos/raw/UCF_videos",
                        help="Carpeta de salida (default: datos/raw/UCF_videos)")
    args = parser.parse_args()

    raiz       = Path(args.entrada)
    dir_salida = Path(args.salida)

    print("\n" + "═" * 62)
    print("  AEGIS — UCF-Crime (Kaggle) → Videos por clase")
    print("═" * 62)

    if not raiz.exists():
        print(f"  ❌ No existe: {raiz}")
        return

    # Detectar los splits disponibles (Train / Test, o la raíz directa)
    splits = [d for d in [raiz / "Train", raiz / "Test", raiz / "train", raiz / "test"]
              if d.exists()]
    if not splits:
        splits = [raiz]   # las carpetas de clase están directamente en la raíz

    print(f"  Entrada:  {raiz}")
    print(f"  Salida:   {dir_salida}")
    print(f"  Splits:   {[s.name for s in splits]}")

    total: dict[str, int] = defaultdict(int)
    for split in splits:
        print(f"\n{'─'*62}\n  Procesando: {split.name}/\n{'─'*62}")
        conteo = procesar_split(split, dir_salida)
        for clase, n in conteo.items():
            total[clase] += n

    print(f"\n{'═' * 62}")
    print(f"  RESULTADO FINAL")
    print(f"{'═' * 62}")
    for clase, n in sorted(total.items()):
        print(f"  {clase:15s}: {n:4d} videos")
    print(f"\n  Videos en: {dir_salida}/<clase>/")
    print(f"""
  PRÓXIMO PASO — segmentar en clips de entrenamiento:

  Los videos ya están organizados por clase AEGIS. Agrega esto
  al MAPEO_CLASES de 02_segmentar_videos.py:

     "UCF_videos/normal":       "normal",
     "UCF_videos/manipulacion": "manipulacion",
     "UCF_videos/arrebato":     "arrebato",

  Luego:
     python datos/scripts_dataset/02_segmentar_videos.py
""")


if __name__ == "__main__":
    main()
