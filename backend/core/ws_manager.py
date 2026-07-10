"""
core/ws_manager.py — Gestiona las conexiones WebSocket activas.

Cuando React abre una conexión a /ws/cam-01, este manager
la registra. Cuando el RLCNN detecta algo en cam-01,
el manager hace broadcast del resultado a TODOS los clientes
conectados a esa cámara (puede haber varios operadores viendo).
"""
from fastapi import WebSocket


class ConnectionManager:
    """
    Maneja múltiples clientes WebSocket por cámara.

    Estructura interna:
        connections = {
            "cam-01": [ws_operador_1, ws_operador_2, ...],
            "cam-02": [ws_operador_1, ...],
        }
    """

    def __init__(self):
        # camera_id → lista de WebSockets conectados
        self.connections: dict[str, list[WebSocket]] = {}

    async def conectar(self, websocket: WebSocket, camera_id: str):
        """Acepta la conexión y la registra bajo la cámara correspondiente."""
        await websocket.accept()
        if camera_id not in self.connections:
            self.connections[camera_id] = []
        self.connections[camera_id].append(websocket)
        print(f"  🔌 WebSocket conectado: {camera_id} "
              f"({len(self.connections[camera_id])} clientes)")

    def desconectar(self, websocket: WebSocket, camera_id: str):
        """Elimina la conexión cuando el cliente se desconecta."""
        clientes = self.connections.get(camera_id, [])
        if websocket in clientes:
            clientes.remove(websocket)
        print(f"  🔌 WebSocket desconectado: {camera_id} "
              f"({len(clientes)} clientes restantes)")

    async def broadcast(self, camera_id: str, mensaje: dict):
        """
        Envía el resultado de detección a todos los clientes
        que están viendo esa cámara.
        Elimina automáticamente conexiones muertas.
        """
        clientes = self.connections.get(camera_id, [])
        caidos   = []

        for ws in clientes:
            try:
                await ws.send_json(mensaje)
            except Exception:
                caidos.append(ws)

        # Limpiar conexiones muertas
        for ws in caidos:
            self.desconectar(ws, camera_id)

    def hay_clientes(self, camera_id: str) -> bool:
        """Devuelve True si hay al menos un cliente conectado a esta cámara."""
        return bool(self.connections.get(camera_id))

    def total_conexiones(self) -> int:
        return sum(len(ws_list) for ws_list in self.connections.values())


# Instancia global — compartida entre todos los routers
ws_manager = ConnectionManager()
