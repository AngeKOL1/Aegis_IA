"""
main.py — Punto de entrada del backend AEGIS.

Inicia FastAPI, carga el modelo RLCNN, abre las cámaras
y expone los endpoints WebSocket + REST para el dashboard React.

Uso:
    cd backend/
    uvicorn main:app --reload --host 0.0.0.0 --port 8000

El frontend React se conecta a:
    WebSocket: ws://localhost:8000/ws/{camera_id}
    REST:      http://localhost:8000/alertas
               http://localhost:8000/metricas
               http://localhost:8000/evidencias
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from core.config      import settings
from services.detector import detector_service
from routers          import ws, alertas, metricas, evidencias


# ── Startup y shutdown ────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Se ejecuta al iniciar y detener el servidor.
    Carga el modelo RLCNN una sola vez al arrancar — no en cada petición.
    """
    print("\n" + "═" * 55)
    print("  AEGIS Backend — Iniciando")
    print("═" * 55)

    # Cargar el modelo RLCNN entrenado
    ruta_modelo = Path("..") / "modelos" / "mejor_modelo_rlcnn.pt"
    if ruta_modelo.exists():
        detector_service.cargar_modelo(str(ruta_modelo))
        print(f"  ✅ Modelo RLCNN cargado desde {ruta_modelo}")
    else:
        print(f"  ⚠️  Modelo no encontrado en {ruta_modelo}")
        print(f"     Ejecuta: python entrenar_rlcnn.py")
        print(f"     El servidor corre pero sin inferencia real.")

    print(f"  📡 WebSocket: ws://localhost:{settings.PORT}/ws/{{camera_id}}")
    print(f"  🌐 API REST:  http://localhost:{settings.PORT}/docs")
    print("═" * 55 + "\n")

    yield   # El servidor corre aquí

    # Shutdown: liberar recursos
    detector_service.liberar()
    print("\n  AEGIS Backend detenido.")


# ── App ───────────────────────────────────────────────────────────────
app = FastAPI(
    title       = "AEGIS API",
    description = "Backend del sistema de detección de comportamientos sospechosos",
    version     = "1.0.0",
    lifespan    = lifespan,
)

# CORS: permite que el dashboard React (localhost:5173 o 3000) se conecte
app.add_middleware(
    CORSMiddleware,
    allow_origins     = settings.CORS_ORIGINS,
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

# Servir las evidencias como archivos estáticos
carpeta_evidencias = Path("..") / "evidencias"
carpeta_evidencias.mkdir(exist_ok=True)
app.mount("/evidencias-files", StaticFiles(directory=str(carpeta_evidencias)), name="evidencias")

# ── Routers ───────────────────────────────────────────────────────────
app.include_router(ws.router)          # WebSocket: /ws/{camera_id}
app.include_router(alertas.router)     # REST: /alertas
app.include_router(metricas.router)    # REST: /metricas
app.include_router(evidencias.router)  # REST: /evidencias


@app.get("/")
async def root():
    return {
        "sistema": "AEGIS",
        "estado":  "activo",
        "modelo":  "cargado" if detector_service.modelo_cargado else "no cargado",
        "docs":    "/docs",
    }
