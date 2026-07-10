"""
02_segmentar_videos.py — Segmenta videos largos en clips cortos y reasigna etiquetas.

Toma los videos de UCF-Crime y ShanghaiTech (que son largos, de 1-10 minutos)
y los corta en clips de 3-7 segundos listos para entrenar el RLCNN.

También remapea las etiquetas de los datasets originales a las 5 clases de AEGIS:
    UCF Robbery  → AEGIS arrebato
    UCF Stealing → AEGIS manipulacion
    UCF Normal   → AEGIS normal
    STech Running→ AEGIS huida
    STech Normal → AEGIS normal

Uso:
    python datos/scripts_dataset/02_segmentar_videos.py

Requisito:
    pip install opencv-python tqdm
"""
import cv2
import json
import shutil
import numpy as np
from pathlib import Path
from collections import defaultdict

try:
    from tqdm import tqdm
    TQDM = True
except ImportError:
    TQDM = False
    print("  (Instala tqdm para barra de progreso: pip install tqdm)")


# ── Configuración ────────────────────────────────────────────────────
DIR_RAW   = Path("datos/raw")
DIR_VIDEO = Path("datos/video")
DIR_LOG   = Path("datos/scripts_dataset")

DURACION_CLIP   = 5      # segundos por clip (entre 3 y 7)
OVERLAP         = 0.5    # solapamiento entre clips (50% = más diversidad)
FPS_MINIMO      = 4      # FPS mínimo del clip de salida
CALIDAD_JPEG    = 85     # calidad de compresión del video de salida
MAX_CLIPS_POR_VIDEO = 20 # evitar que un video largo domine el dataset


# ── Mapeo de etiquetas ────────────────────────────────────────────────
# dataset_origen → (patron_de_ruta, clase_aegis)
MAPEO_CLASES = {
    # UCF-Crime
    "UCF-Crime/Robbery":    "arrebato",
    "UCF-Crime/Stealing":   "manipulacion",
    "UCF_videos/normal":     "normal",
    "UCF_videos/manipulacion":"manipulacion", 
      # también es manipulación furtiva
    "UCF_videos/arrebato":     "arrebato",
    "UCF-Crime/Assault":    "arrebato",      # agresión física
    # ShanghaiTech — los videos normales y anómalos
    "ShanghaiTech/training/videos": "normal",   # ajustar según estructura real
    # Tus propios videos grabados en Cajamarca
    "propios/normal":       "normal",
    "propios/acecho":       "acecho",
    "propios/manipulacion": "manipulacion",
    "propios/arrebato":     "arrebato",
    "propios/huida":        "huida",
}

EXTENSIONES_VIDEO = {".mp4", ".avi", ".mov", ".mkv", ".mpeg", ".mpg", ".wmv"}


# ════════════════════════════════════════════════════════════════════════
class SegmentadorVideo:

    def __init__(self, duracion_seg: float = 5.0, overlap: float = 0.5,
                 max_clips: int = 20):
        self.duracion_seg  = duracion_seg
        self.overlap       = overlap
        self.max_clips     = max_clips

    def segmentar(self, ruta_video: Path, dir_salida: Path,
                  clase: str, prefijo: str = "") -> int:
        """
        Corta un video largo en clips de duracion_seg segundos.

        Returns:
            Número de clips generados.
        """
        cap = cv2.VideoCapture(str(ruta_video))
        if not cap.isOpened():
            print(f"  ⚠️  No se pudo abrir: {ruta_video.name}")
            return 0

        fps_orig    = cap.get(cv2.CAP_PROP_FPS) or 25
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duracion_total = total_frames / fps_orig

        frames_clip  = int(self.duracion_seg * fps_orig)
        frames_step  = int(frames_clip * (1 - self.overlap))
        fps_salida   = min(fps_orig, 15)  # máximo 15 FPS de salida

        dir_salida.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')

        clips_generados = 0
        inicio = 0

        while inicio + frames_clip <= total_frames and clips_generados < self.max_clips:
            # Extraer frames del clip
            cap.set(cv2.CAP_PROP_POS_FRAMES, inicio)
            frames = []

            for _ in range(frames_clip):
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)

            if len(frames) < frames_clip * 0.8:  # mínimo 80% de frames
                break

            # Calcular calidad del clip (descartar clips muy oscuros o estáticos)
            if not self._clip_valido(frames):
                inicio += frames_step
                continue

            # Nombre del archivo de salida
            nombre_origen = ruta_video.stem[:20].replace(" ", "_")
            nombre_clip   = f"{clase}_{prefijo}{nombre_origen}_{clips_generados:03d}.mp4"
            ruta_clip     = dir_salida / clase / nombre_clip
            ruta_clip.parent.mkdir(exist_ok=True)

            # Guardar clip
            h, w = frames[0].shape[:2]
            writer = cv2.VideoWriter(str(ruta_clip), fourcc, fps_salida, (w, h))
            for frame in frames:
                writer.write(frame)
            writer.release()

            clips_generados += 1
            inicio += frames_step

        cap.release()
        return clips_generados

    def _clip_valido(self, frames: list) -> bool:
        """
        Descarta clips de baja calidad:
        - Demasiado oscuros (puede ser noche sin IR)
        - Completamente estáticos (cámara fija sin movimiento)
        """
        if not frames:
            return False

        muestra = frames[len(frames)//2]
        brillo  = cv2.cvtColor(muestra, cv2.COLOR_BGR2GRAY).mean()

        # Demasiado oscuro
        if brillo < 20:
            return False

        # Verificar si hay movimiento (diferencia entre primer y último frame)
        if len(frames) > 10:
            f1 = cv2.cvtColor(frames[0],  cv2.COLOR_BGR2GRAY).astype(float)
            f2 = cv2.cvtColor(frames[-1], cv2.COLOR_BGR2GRAY).astype(float)
            diff = np.abs(f1 - f2).mean()
            if diff < 2.0:   # completamente estático
                return False

        return True


# ════════════════════════════════════════════════════════════════════════
def encontrar_videos_por_clase() -> dict[str, list[Path]]:
    """
    Busca videos en datos/raw/ y los agrupa por clase AEGIS según el mapeo.
    """
    videos_por_clase: dict[str, list[Path]] = defaultdict(list)

    for patron_ruta, clase_aegis in MAPEO_CLASES.items():
        carpeta = DIR_RAW / patron_ruta
        if not carpeta.exists():
            continue
        for ext in EXTENSIONES_VIDEO:
            for video in carpeta.rglob(f"*{ext}"):
                videos_por_clase[clase_aegis].append(video)

    return dict(videos_por_clase)


def mostrar_resumen(videos_por_clase: dict) -> None:
    print("\n  Videos encontrados en datos/raw/:\n")
    total = 0
    for clase, videos in sorted(videos_por_clase.items()):
        print(f"  {clase:15s}: {len(videos):3d} videos")
        total += len(videos)

    if total == 0:
        print("  ❌ No se encontraron videos en datos/raw/")
        print("  → Ejecuta primero: python datos/scripts_dataset/01_descargar_datasets.py")
    else:
        print(f"\n  Total: {total} videos")


# ════════════════════════════════════════════════════════════════════════
def main():
    print("\n" + "═"*62)
    print("  AEGIS — Segmentación de Videos en Clips de Entrenamiento")
    print("═"*62)

    # 1. Encontrar videos disponibles
    videos_por_clase = encontrar_videos_por_clase()
    mostrar_resumen(videos_por_clase)

    if not videos_por_clase:
        return

    # 2. Confirmar antes de procesar
    total_videos = sum(len(v) for v in videos_por_clase.values())
    print(f"\n  Se generarán clips de {DURACION_CLIP}s con {OVERLAP*100:.0f}% de solapamiento.")
    print(f"  Máximo {MAX_CLIPS_POR_VIDEO} clips por video.")
    resp = input(f"\n  ¿Continuar con {total_videos} videos? (s/N): ").strip().lower()
    if resp != 's':
        print("  Cancelado.")
        return

    # 3. Segmentar
    segmentador = SegmentadorVideo(DURACION_CLIP, OVERLAP, MAX_CLIPS_POR_VIDEO)
    registro    = {}
    total_clips = 0

    for clase, videos in videos_por_clase.items():
        print(f"\n  Procesando: {clase} ({len(videos)} videos)")
        clips_clase = 0
        iterador = tqdm(videos, desc=f"  {clase}") if TQDM else videos

        for i, ruta_video in enumerate(iterador):
            n = segmentador.segmentar(
                ruta_video  = ruta_video,
                dir_salida  = DIR_VIDEO,
                clase       = clase,
                prefijo     = f"ext{i:03d}_",
            )
            clips_clase += n
            if not TQDM:
                print(f"    {ruta_video.name[:50]} → {n} clips")

        print(f"  ✓ {clase}: {clips_clase} clips generados")
        registro[clase] = clips_clase
        total_clips    += clips_clase

    # 4. Resumen final
    print(f"\n{'═'*62}")
    print(f"  RESULTADO")
    print(f"{'═'*62}")
    for clase, n_clips in sorted(registro.items()):
        barra = "█" * min(n_clips, 40) + "░" * max(0, 40 - n_clips)
        print(f"  {clase:15s} {n_clips:4d} clips  [{barra}]")
    print(f"\n  Total: {total_clips} clips en datos/video/")

    # 5. Guardar registro
    with open(DIR_LOG / "registro_segmentacion.json", "w") as f:
        json.dump({"total_clips": total_clips, "por_clase": registro}, f, indent=2)

    print(f"\n  Próximo paso:")
    if total_clips < 100:
        print(f"  ⚠️  Pocos clips ({total_clips}). Recomendado: 100+ por clase.")
        print(f"     Descarga más videos o graba más clips propios.")
    else:
        print(f"  → python datos/scripts_dataset/04_integrar_dataset.py")
        print(f"  → python entrenar_rlcnn.py")


if __name__ == "__main__":
    main()
