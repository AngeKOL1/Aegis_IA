"""
03_setup_cvat.py — Configura CVAT para etiquetar y revisar clips de video.

CVAT (Computer Vision Annotation Tool) es la herramienta de etiquetado
de video usada por Intel, Meta y los principales labs de IA.
Permite revisar clips, corregir etiquetas y exportar en formatos estándar.

Uso:
    python datos/scripts_dataset/03_setup_cvat.py

Requisito:
    Docker Desktop instalado (https://www.docker.com/products/docker-desktop)
"""
import subprocess
import sys
import json
from pathlib import Path


DOCKER_COMPOSE_CONTENT = """# docker-compose.yml para CVAT
# Generado automáticamente por AEGIS setup

version: "3.3"

services:
  cvat_db:
    container_name: cvat_db
    image: postgres:15-alpine
    restart: always
    environment:
      POSTGRES_USER: root
      POSTGRES_DB:   cvat
      POSTGRES_HOST_AUTH_METHOD: trust

  cvat_redis:
    container_name: cvat_redis
    image: redis:7.0-alpine
    restart: always

  cvat_server:
    container_name: cvat_server
    image: cvat/server:latest
    restart: always
    depends_on:
      - cvat_db
      - cvat_redis
    environment:
      DJANGO_MODWSGI_EXTRA_ARGS: ""
      ALLOWED_HOSTS: "*"
      CVAT_REDIS_HOST: cvat_redis
      CVAT_POSTGRES_HOST: cvat_db
    ports:
      - "8080:8080"
    volumes:
      - cvat_data:/home/django/data
      - cvat_keys:/home/django/keys
      - cvat_logs:/home/django/logs

  cvat_ui:
    container_name: cvat_ui
    image: cvat/ui:latest
    restart: always
    depends_on:
      - cvat_server
    ports:
      - "8081:80"

volumes:
  cvat_data:
  cvat_keys:
  cvat_logs:
"""


LABELS_AEGIS = [
    {"name": "normal",       "color": "#34B27B", "attributes": []},
    {"name": "acecho",       "color": "#E3B23D", "attributes": []},
    {"name": "manipulacion", "color": "#E08A3E", "attributes": []},
    {"name": "arrebato",     "color": "#E2483F", "attributes": []},
    {"name": "huida",        "color": "#B23E78", "attributes": []},
]


def verificar_docker() -> bool:
    try:
        result = subprocess.run(["docker", "--version"],
                                capture_output=True, text=True)
        if result.returncode == 0:
            print(f"  ✓ Docker: {result.stdout.strip()}")
            return True
    except FileNotFoundError:
        pass
    return False


def instalar_cvat():
    """Genera el docker-compose y arranca CVAT."""
    ruta_compose = Path("datos/scripts_dataset/docker-compose-cvat.yml")
    ruta_compose.write_text(DOCKER_COMPOSE_CONTENT)
    print(f"  ✓ docker-compose generado: {ruta_compose}")

    print("\n  Iniciando CVAT con Docker...")
    try:
        subprocess.run(
            ["docker", "compose", "-f", str(ruta_compose), "up", "-d"],
            check=True
        )
        print("  ✓ CVAT iniciado")
    except subprocess.CalledProcessError as e:
        print(f"  ❌ Error iniciando Docker: {e}")
        return False
    return True


def guardar_config_labels():
    """Guarda la configuración de etiquetas para importar en CVAT."""
    ruta = Path("datos/scripts_dataset/cvat_labels_aegis.json")
    with open(ruta, "w") as f:
        json.dump(LABELS_AEGIS, f, indent=2)
    print(f"  ✓ Labels guardadas: {ruta}")


def main():
    print("\n" + "═"*62)
    print("  CVAT — Setup para Anotación de Videos AEGIS")
    print("═"*62)

    # Guardar labels
    guardar_config_labels()

    # Verificar Docker
    print("\n[1/3] Verificando Docker...")
    tiene_docker = verificar_docker()

    if tiene_docker:
        print("\n[2/3] Instalando CVAT...")
        ok = instalar_cvat()
    else:
        print("""
  ❌ Docker no está instalado.

  INSTALACIÓN:
  1. Ve a: https://www.docker.com/products/docker-desktop
  2. Descarga Docker Desktop para Windows
  3. Instala y reinicia la PC
  4. Vuelve a ejecutar este script
""")
        ok = False

    print("\n[3/3] Instrucciones de uso...")
    print(f"""
  ╔══════════════════════════════════════════════════════════════╗
  ║              CVAT — Guía de Uso para AEGIS                  ║
  ╚══════════════════════════════════════════════════════════════╝

  {"✅ CVAT está corriendo" if ok else "⏳ Inicia CVAT cuando Docker esté instalado"}

  ACCESO:
  → Abre: http://localhost:8081
  → Usuario: admin (configurar en el primer acceso)

  FLUJO DE TRABAJO EN CVAT:

  1. CREAR PROYECTO
     → Projects → Create new project
     → Nombre: "AEGIS - Comportamientos sospechosos"
     → Labels: Importa datos/scripts_dataset/cvat_labels_aegis.json
       (usa los 5 colores del dashboard: normal, acecho, manipulacion, arrebato, huida)

  2. CREAR TAREA DE ANOTACIÓN
     → Tasks → Create new task
     → Subir los clips de datos/video/ que quieras revisar
     → Frame step: 8 (analiza 1 de cada 8 frames, suficiente para comportamiento)

  3. ANOTAR (revisar y corregir etiquetas)
     → Para cada clip, selecciona la etiqueta correcta
     → Usa la barra de tiempo para ver el clip completo
     → Si el clip tiene múltiples comportamientos, etiqueta el predominante

  4. EXPORTAR
     → Task → Export → Formato: "CVAT for video 1.1" o "YOLO 1.1"
     → Guarda en: datos/scripts_dataset/cvat_export/

  5. INTEGRAR
     → python datos/scripts_dataset/04_integrar_dataset.py

  ATAJOS ÚTILES EN CVAT:
  F   → Frame siguiente
  D   → Frame anterior
  N   → Siguiente anotación
  Del → Eliminar anotación seleccionada
  Ctrl+S → Guardar

  CUÁNDO USAR CVAT vs NO USARLO:
  ✓ Para clips de YouTube o UCF-Crime sin etiqueta exacta
  ✓ Para revisar clips sintéticos antes de entrenar
  ✗ No necesitas CVAT para tus videos propios ya organizados en carpetas
""")

    print("  Próximo paso: http://localhost:8081")
    print("  Luego: python datos/scripts_dataset/04_integrar_dataset.py\n")


if __name__ == "__main__":
    main()
