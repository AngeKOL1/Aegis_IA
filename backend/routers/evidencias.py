"""
routers/evidencias.py — Endpoint REST para listar las evidencias guardadas.
"""
from fastapi import APIRouter
from services.alert_service import alert_service

router = APIRouter(prefix="/evidencias", tags=["Evidencias"])


@router.get("/")
async def listar_evidencias():
    """
    Lista los fotogramas guardados como evidencia.
    React los muestra en la galería de la página de Evidencias.
    Cada evidencia tiene una URL directa al archivo JPEG.
    """
    return alert_service.listar_evidencias()
