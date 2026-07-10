"""
services/alert_service.py — Guarda y recupera alertas con sus evidencias.

Cuando el RLCNN detecta un comportamiento sospechoso con alta confianza:
  1. Guarda el frame como imagen JPEG en evidencias/
  2. Registra la alerta en alertas.json (historial persistente)

Esta implementación usa archivos JSON y JPEG sin base de datos,
suficiente para un prototipo. En producción se reemplazaría por
SQLite o PostgreSQL.
"""
import cv2
import json
import asyncio
import aiofiles
from datetime import datetime
from pathlib  import Path


# Rutas (relativas a antifraude-ml/)
DIR_EVIDENCIAS = Path("..") / "evidencias"
ARCHIVO_ALERTAS = Path("..") / "evidencias" / "alertas.json"

NOMBRES_COMPORTAMIENTO = {
    "normal":       "Normal",
    "acecho":       "Acecho",
    "manipulacion": "Manipulación",
    "arrebato":     "Arrebato",
    "huida":        "Huida",
}


class AlertService:
    """
    Gestiona el historial de alertas y las evidencias fotográficas.
    """

    def __init__(self):
        DIR_EVIDENCIAS.mkdir(parents=True, exist_ok=True)
        if not ARCHIVO_ALERTAS.exists():
            ARCHIVO_ALERTAS.write_text("[]", encoding="utf-8")
        self._lock = asyncio.Lock()

    # ── Guardar ───────────────────────────────────────────────────────
    async def guardar_alerta(
        self,
        camera_id:  str,
        camera_name: str,
        resultado:  dict,
        frame_bgr,
        timestamp:  str,
    ) -> dict:
        """
        Guarda la evidencia fotográfica y registra la alerta en el historial.

        Returns:
            La alerta guardada como dict.
        """
        # Nombre del archivo de evidencia
        ts_limpio  = timestamp.replace(":", "-").replace(".", "-")[:19]
        nombre_img = f"ALERTA_{resultado['behavior']}_{ts_limpio}_{camera_id}.jpg"
        ruta_img   = DIR_EVIDENCIAS / nombre_img

        # Guardar el frame como JPEG
        cv2.imwrite(str(ruta_img), frame_bgr)

        # Construir el objeto alerta
        alerta = {
            "id":          f"{camera_id}_{ts_limpio}",
            "camera_id":   camera_id,
            "camera_name": camera_name,
            "behavior":    resultado["behavior"],
            "confidence":  resultado["confidence"],
            "probabilities": resultado["probabilities"],
            "timestamp":   timestamp,
            "evidencia":   nombre_img,
            "vista":       False,
        }

        # Agregar al historial JSON (con lock para evitar escrituras simultáneas)
        async with self._lock:
            alertas = await self._leer_alertas()
            alertas.insert(0, alerta)           # Más reciente primero
            alertas = alertas[:500]             # Máximo 500 alertas guardadas
            await self._escribir_alertas(alertas)

        print(f"  🚨 Alerta guardada: {alerta['id']} "
              f"({resultado['behavior']} {resultado['confidence']:.0%})")
        return alerta

    # ── Leer ──────────────────────────────────────────────────────────
    async def obtener_alertas(
        self,
        limite:    int  = 50,
        behavior:  str | None = None,
        camera_id: str | None = None,
    ) -> list[dict]:
        """
        Devuelve el historial de alertas con filtros opcionales.
        """
        alertas = await self._leer_alertas()

        if behavior:
            alertas = [a for a in alertas if a["behavior"] == behavior]
        if camera_id:
            alertas = [a for a in alertas if a["camera_id"] == camera_id]

        return alertas[:limite]

    async def marcar_vista(self, alerta_id: str) -> bool:
        """Marca una alerta como vista por el operador."""
        async with self._lock:
            alertas = await self._leer_alertas()
            for a in alertas:
                if a["id"] == alerta_id:
                    a["vista"] = True
                    break
            else:
                return False
            await self._escribir_alertas(alertas)
        return True

    def listar_evidencias(self) -> list[dict]:
        """Lista los archivos de evidencia guardados."""
        archivos = sorted(
            DIR_EVIDENCIAS.glob("ALERTA_*.jpg"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        return [
            {
                "nombre":  f.name,
                "url":     f"/evidencias-files/{f.name}",
                "tamanio": f.stat().st_size,
                "fecha":   datetime.fromtimestamp(f.stat().st_mtime).isoformat(),
            }
            for f in archivos[:100]
        ]

    # ── I/O JSON ──────────────────────────────────────────────────────
    async def _leer_alertas(self) -> list[dict]:
        try:
            async with aiofiles.open(ARCHIVO_ALERTAS, "r", encoding="utf-8") as f:
                contenido = await f.read()
            return json.loads(contenido) if contenido.strip() else []
        except Exception:
            return []

    async def _escribir_alertas(self, alertas: list[dict]) -> None:
        async with aiofiles.open(ARCHIVO_ALERTAS, "w", encoding="utf-8") as f:
            await f.write(json.dumps(alertas, ensure_ascii=False, indent=2))


# Instancia global
alert_service = AlertService()
