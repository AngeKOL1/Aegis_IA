"""
routers/ws.py — Endpoints WebSocket para el dashboard React.

Cuando React hace:
    const ws = new WebSocket('ws://localhost:8000/ws/cam-01')

Este router acepta la conexión, inicia el bucle de la cámara si
no estaba corriendo, y mantiene el canal abierto para recibir
las predicciones del RLCNN en tiempo real.
"""
import asyncio
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from core.config      import settings
from core.ws_manager   import ws_manager
from services.camera_manager import bucle_camara

router = APIRouter(tags=["WebSocket"])

# Tareas de cámara activas (para no duplicarlas)
_tareas_activas: dict[str, asyncio.Task] = {}


@router.websocket("/ws/{camera_id}")
async def websocket_camara(websocket: WebSocket, camera_id: str):
    """
    Endpoint WebSocket por cámara.

    React se conecta aquí para recibir predicciones en tiempo real.
    Cada mensaje recibido tiene el formato definido en camera_manager.py:
    {
        camera_id, camera_name, behavior, confidence,
        probabilities, frame (base64), timestamp, is_alert
    }
    """
    # Validar que la cámara existe en la configuración
    if camera_id not in settings.CAMARAS:
        await websocket.close(code=4004, reason=f"Cámara {camera_id} no existe")
        return

    # Registrar la conexión del cliente
    await ws_manager.conectar(websocket, camera_id)

    # Iniciar el bucle de la cámara si no está corriendo
    if camera_id not in _tareas_activas or _tareas_activas[camera_id].done():
        fuente = settings.CAMARAS[camera_id]
        _tareas_activas[camera_id] = asyncio.create_task(
            bucle_camara(camera_id, fuente),
            name=f"camara-{camera_id}"
        )
        print(f"  ▶  Bucle iniciado para {camera_id}")

    # Mantener la conexión abierta hasta que el cliente se desconecte
    try:
        while True:
            # Esperar mensajes del cliente (ej: comandos del operador)
            data = await websocket.receive_text()
            # Por ahora solo logeamos — en el futuro podrían ser comandos
            print(f"  ← Mensaje de cliente en {camera_id}: {data}")
    except WebSocketDisconnect:
        ws_manager.desconectar(websocket, camera_id)


@router.get("/ws/status")
async def estado_websocket():
    """Estado de las conexiones WebSocket activas."""
    return {
        "conexiones_totales": ws_manager.total_conexiones(),
        "camaras_activas":    list(_tareas_activas.keys()),
        "camaras_con_clientes": {
            cam_id: len(clientes)
            for cam_id, clientes in ws_manager.connections.items()
            if clientes
        }
    }
