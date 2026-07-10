# AEGIS Backend — FastAPI

El backend que conecta el modelo RLCNN con el dashboard React.

## Estructura

```
backend/
├── main.py                  ← Punto de entrada FastAPI
├── core/
│   ├── config.py            ← Configuración (cámaras, umbrales)
│   └── ws_manager.py        ← Gestor de conexiones WebSocket
├── services/
│   ├── detector.py          ← Carga RLCNN, ejecuta inferencia
│   ├── camera_manager.py    ← Bucle de captura OpenCV → RLCNN
│   └── alert_service.py     ← Guarda alertas y evidencias
├── routers/
│   ├── ws.py                ← WebSocket /ws/{camera_id}
│   ├── alertas.py           ← GET /alertas
│   ├── metricas.py          ← GET /metricas
│   └── evidencias.py        ← GET /evidencias
└── requirements.txt
```

## Setup

```bash
# Desde la carpeta antifraude-ml/backend/
pip install -r requirements.txt

# Iniciar el servidor
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

## Endpoints

| Tipo | URL | Descripción |
|------|-----|-------------|
| WebSocket | `ws://localhost:8000/ws/cam-01` | Predicciones en tiempo real |
| GET | `/alertas` | Historial de alertas |
| GET | `/metricas` | F1, precisión, recall del modelo |
| GET | `/evidencias` | Lista de fotogramas guardados |
| GET | `/docs` | Documentación Swagger automática |

## Configurar cámaras

Edita `core/config.py`:

```python
CAMARAS = {
    "cam-01": 0,           # Webcam por defecto
    "cam-02": 1,           # Segunda webcam
    "cam-03": "rtsp://...", # Cámara IP
    "cam-04": "video.mp4",  # Archivo de video
}
```

## Mensaje WebSocket (lo que recibe React)

```json
{
  "camera_id":   "cam-01",
  "camera_name": "Mercado Central",
  "behavior":    "acecho",
  "confidence":  0.76,
  "probabilities": {
    "normal": 0.12, "acecho": 0.76,
    "manipulacion": 0.08, "arrebato": 0.03, "huida": 0.01
  },
  "frame":     "data:image/jpeg;base64,...",
  "timestamp": "2025-07-03T14:32:07Z",
  "is_alert":  true
}
```
