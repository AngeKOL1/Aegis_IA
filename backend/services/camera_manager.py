"""
services/camera_manager.py — Bucle de captura y análisis por cámara.

Este es el motor en tiempo real de AEGIS:
  1. Captura frames de la cámara con OpenCV
  2. Los preprocesa (resize, normalización)
  3. Los acumula en un buffer de N frames
  4. Cuando el buffer está lleno, llama al RLCNN (en un thread separado)
  5. Codifica el frame actual como JPEG en base64
  6. Hace broadcast del resultado a los clientes WebSocket conectados
  7. Si la confianza supera el umbral, guarda la alerta

La inferencia PyTorch se ejecuta en un ThreadPoolExecutor porque
PyTorch es SÍNCRONO — no puede correr directamente en el event
loop de asyncio sin bloquearlo.
"""
import asyncio
import base64
import cv2
import numpy as np
from collections import deque
from datetime    import datetime, timezone
from concurrent.futures import ThreadPoolExecutor

from core.config    import settings
from core.ws_manager import ws_manager
from services.detector    import detector_service
from services.alert_service import alert_service

# Thread pool para la inferencia PyTorch (no bloquea el event loop)
_executor = ThreadPoolExecutor(max_workers=4)


# ════════════════════════════════════════════════════════════════════════
def _encode_frame(frame: np.ndarray, quality: int = 75) -> str:
    """
    Convierte un frame OpenCV (BGR numpy array) a una string base64
    que React puede usar directamente como src de un <img>.
    """
    _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    b64 = base64.b64encode(buffer.tobytes()).decode('utf-8')
    return f"data:image/jpeg;base64,{b64}"


# ════════════════════════════════════════════════════════════════════════
async def bucle_camara(camera_id: str, fuente: int | str) -> None:
    """
    Bucle principal de captura y análisis para una cámara.

    Se ejecuta como background task de FastAPI.
    Corre indefinidamente hasta que el servidor se detiene.

    Args:
        camera_id:  identificador de la cámara (ej: "cam-01")
        fuente:     0 para webcam, ruta str para archivo o IP cam
    """
    nombre = settings.NOMBRES_CAMARAS.get(camera_id, camera_id)
    print(f"  📷 Iniciando cámara: {camera_id} ({nombre}) — fuente: {fuente}")

    prep   = detector_service.prep
    buffer = deque(maxlen=settings.N_FRAMES)
    loop   = asyncio.get_event_loop()

    cap = cv2.VideoCapture(fuente)
    if not cap.isOpened():
        print(f"  ❌ No se pudo abrir la cámara {camera_id} (fuente: {fuente})")
        return

    frame_num   = 0
    ANALIZAR_CADA = 4   # Analizar el clip cada N frames (equilibrio velocidad/carga)

    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                print(f"  ⚠️  Cámara {camera_id} sin frames — reintentando en 3s")
                await asyncio.sleep(3)
                cap.release()
                cap = cv2.VideoCapture(fuente)
                continue

            frame_num += 1

            # ── 1. Preprocesar frame y añadir al buffer ─────────────────
            if prep:
                frame_proc = prep.preprocesar_frame(frame_bgr)
                buffer.append(frame_proc)

            # ── 2. Analizar cuando el buffer esté lleno ─────────────────
            if len(buffer) == settings.N_FRAMES and frame_num % ANALIZAR_CADA == 0:

                # Ejecutar inferencia PyTorch en thread separado
                # (no bloquea el event loop de FastAPI)
                resultado = await loop.run_in_executor(
                    _executor,
                    detector_service.analizar_clip,
                    list(buffer),
                )

                # ── 3. Construir mensaje para WebSocket ──────────────────
                ts       = datetime.now(timezone.utc).isoformat()
                is_alert = (
                    resultado["clase_idx"] != 0
                    and resultado["confidence"] >= settings.UMBRAL_ALERTA
                )

                mensaje = {
                    "camera_id":     camera_id,
                    "camera_name":   nombre,
                    "behavior":      resultado["behavior"],
                    "confidence":    resultado["confidence"],
                    "probabilities": resultado["probabilities"],
                    "frame":         _encode_frame(frame_bgr),   # JPEG base64
                    "timestamp":     ts,
                    "is_alert":      is_alert,
                }

                # ── 4. Enviar a clientes React conectados ────────────────
                await ws_manager.broadcast(camera_id, mensaje)

                # ── 5. Guardar alerta si supera el umbral ────────────────
                if is_alert:
                    await alert_service.guardar_alerta(
                        camera_id, nombre, resultado, frame_bgr, ts
                    )

            # Pequeña pausa para no saturar la CPU
            # 33ms ≈ 30 FPS de captura (la inferencia ocurre más lento)
            await asyncio.sleep(0.033)

    except asyncio.CancelledError:
        print(f"  ⏹  Cámara {camera_id} detenida")
    finally:
        cap.release()


# ════════════════════════════════════════════════════════════════════════
async def iniciar_todas_las_camaras() -> list[asyncio.Task]:
    """
    Lanza un bucle_camara() como background task para cada cámara
    definida en settings.CAMARAS.

    Devuelve la lista de tasks para poder cancelarlas en el shutdown.
    """
    tasks = []
    for camera_id, fuente in settings.CAMARAS.items():
        task = asyncio.create_task(
            bucle_camara(camera_id, fuente),
            name=f"camara-{camera_id}"
        )
        tasks.append(task)
    return tasks
