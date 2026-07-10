"""
routers/metricas.py — Endpoint REST para las métricas del modelo RLCNN.
"""
from fastapi import APIRouter
from services.detector import detector_service

router = APIRouter(prefix="/metricas", tags=["Métricas"])


@router.get("/")
async def obtener_metricas():
    """
    Devuelve las métricas del modelo cargado.
    React lo usa para el panel de Desempeño del modelo.
    """
    if not detector_service.modelo_cargado:
        return {"error": "Modelo no cargado", "modelo_cargado": False}

    return {
        "modelo_cargado": True,
        **detector_service.info_modelo,
        "clases": ["Normal", "Acecho", "Manipulación", "Arrebato", "Huida"],
        "umbral_alerta": 0.70,
    }
