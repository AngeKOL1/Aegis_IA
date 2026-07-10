"""
routers/alertas.py — Endpoints REST para el historial de alertas.
"""
from fastapi import APIRouter, Query
from services.alert_service import alert_service

router = APIRouter(prefix="/alertas", tags=["Alertas"])


@router.get("/")
async def listar_alertas(
    limite:    int        = Query(50, le=200),
    behavior:  str | None = Query(None),
    camera_id: str | None = Query(None),
):
    """
    Devuelve el historial de alertas con filtros opcionales.
    React lo usa para poblar el panel lateral y la página de Alertas.
    """
    return await alert_service.obtener_alertas(
        limite    = limite,
        behavior  = behavior,
        camera_id = camera_id,
    )


@router.patch("/{alerta_id}/vista")
async def marcar_vista(alerta_id: str):
    """Marca una alerta como vista por el operador."""
    ok = await alert_service.marcar_vista(alerta_id)
    if not ok:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Alerta no encontrada")
    return {"ok": True}
