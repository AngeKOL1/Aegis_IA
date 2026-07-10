"""
04_integrar_dataset.py — Consolida todos los clips en datos/video/ y muestra estadísticas.

Después de:
  - Segmentar UCF-Crime y ShanghaiTech (script 02)
  - Revisar con CVAT (script 03)
  - Grabar tus propios clips en Cajamarca

Este script verifica que tienes suficientes clips por clase,
detecta desbalance y sugiere qué falta.

Uso:
    python datos/scripts_dataset/04_integrar_dataset.py
"""
import json
import random
import shutil
import cv2
import numpy as np
from pathlib import Path
from collections import Counter


DIR_VIDEO = Path("datos/video")
CLASES    = ["normal", "acecho", "manipulacion", "arrebato", "huida"]
COLORES   = {"normal":"🟢","acecho":"🟡","manipulacion":"🟠","arrebato":"🔴","huida":"🟣"}

# Mínimos recomendados para un modelo útil
MINIMO_POR_CLASE    = 30
RECOMENDADO_CLASE   = 100
EXTENSIONES         = {".avi", ".mp4", ".mov", ".mkv"}


def contar_clips() -> dict[str, int]:
    conteo = {}
    for clase in CLASES:
        carpeta = DIR_VIDEO / clase
        if carpeta.exists():
            n = sum(1 for f in carpeta.iterdir() if f.suffix.lower() in EXTENSIONES)
            conteo[clase] = n
        else:
            conteo[clase] = 0
    return conteo


def verificar_clips(ruta: Path) -> dict:
    """Verifica que un clip es legible y devuelve sus metadatos."""
    cap = cv2.VideoCapture(str(ruta))
    ok  = cap.isOpened()
    if ok:
        fps    = cap.get(cv2.CAP_PROP_FPS)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duracion = frames / fps if fps > 0 else 0
    cap.release()
    return {"ok": ok, "fps": fps if ok else 0, "duracion": duracion if ok else 0,
            "resolucion": f"{w}×{h}" if ok else "?"}


def limpiar_clips_invalidos(dry_run: bool = True) -> int:
    """Elimina clips corruptos o demasiado cortos."""
    eliminados = 0
    for clase in CLASES:
        carpeta = DIR_VIDEO / clase
        if not carpeta.exists():
            continue
        for archivo in carpeta.iterdir():
            if archivo.suffix.lower() not in EXTENSIONES:
                continue
            meta = verificar_clips(archivo)
            if not meta["ok"] or meta["duracion"] < 1.5:
                if dry_run:
                    print(f"  [DRY RUN] Eliminaría: {archivo.name} (duracion={meta['duracion']:.1f}s)")
                else:
                    archivo.unlink()
                    print(f"  🗑️  Eliminado: {archivo.name}")
                eliminados += 1
    return eliminados


def balancear_dataset(conteo: dict[str, int]) -> None:
    """
    Sugiere estrategias de balanceo si hay clases muy desbalanceadas.
    """
    max_clips = max(conteo.values()) if conteo.values() else 0
    min_clips = min(conteo.values()) if conteo.values() else 0

    if max_clips == 0:
        return

    ratio = min_clips / max_clips if max_clips > 0 else 0

    if ratio < 0.3:
        print(f"""
  ⚠️  Dataset muy desbalanceado (ratio: {ratio:.2f})
     La clase con más clips tiene {max_clips}x más que la mínima.

  SOLUCIONES:
  1. Data augmentation automática (ya incluido en entrenar_rlcnn.py con flip horizontal)
  2. Grabar más clips de las clases con menos ejemplos
  3. Reducir los clips de las clases más grandes (undersampling):
     → Ejecuta: python datos/scripts_dataset/04_integrar_dataset.py --undersample
""")
    elif ratio < 0.6:
        print(f"  ⚠️  Leve desbalance (ratio: {ratio:.2f}) — el modelo compensará con pesos de clase")
    else:
        print(f"  ✓ Dataset bien balanceado (ratio: {ratio:.2f})")


def undersample(conteo: dict[str, int]) -> None:
    """Elimina aleatoriamente clips de las clases sobrerepresentadas."""
    min_clips = min(conteo.values())
    if min_clips == 0:
        print("  ❌ Hay clases vacías — no se puede hacer undersample")
        return

    print(f"  Reduciendo todas las clases a {min_clips} clips...")
    for clase in CLASES:
        carpeta = DIR_VIDEO / clase
        if not carpeta.exists():
            continue
        clips = [f for f in carpeta.iterdir() if f.suffix.lower() in EXTENSIONES]
        if len(clips) > min_clips:
            a_eliminar = random.sample(clips, len(clips) - min_clips)
            for f in a_eliminar:
                f.unlink()
            print(f"  {clase}: {len(clips)} → {min_clips} clips")


def main():
    import sys
    hacer_undersample = "--undersample" in sys.argv

    print("\n" + "═"*62)
    print("  AEGIS — Integración y Verificación del Dataset de Video")
    print("═"*62)

    conteo = contar_clips()

    # Mostrar estado actual
    print("\n  ESTADO ACTUAL DEL DATASET:\n")
    print(f"  {'Clase':15s}  {'Clips':>6}  {'Estado'}")
    print(f"  {'─'*50}")

    total = 0
    for clase in CLASES:
        n      = conteo[clase]
        total += n
        emoji  = COLORES[clase]
        if n == 0:
            estado = "❌ VACÍO — necesitas clips"
        elif n < MINIMO_POR_CLASE:
            estado = f"⚠️  Pocos — mínimo recomendado: {MINIMO_POR_CLASE}"
        elif n < RECOMENDADO_CLASE:
            estado = f"🆗 Aceptable — ideal: {RECOMENDADO_CLASE}+"
        else:
            estado = "✅ Suficiente"
        barra = "█" * min(n // 3, 20) + "░" * max(0, 20 - n // 3)
        print(f"  {emoji} {clase:13s}  {n:6d}  [{barra}]  {estado}")

    print(f"\n  Total: {total} clips\n")

    # Verificar calidad
    print("  Verificando integridad de clips...")
    invalidos = limpiar_clips_invalidos(dry_run=True)
    if invalidos > 0:
        resp = input(f"  Encontrados {invalidos} clips inválidos. ¿Eliminar? (s/N): ").strip().lower()
        if resp == 's':
            limpiar_clips_invalidos(dry_run=False)

    # Analizar balance
    print("\n  ANÁLISIS DE BALANCE:")
    balancear_dataset(conteo)

    if hacer_undersample:
        print("\n  Aplicando undersampling...")
        undersample(conteo)
        conteo = contar_clips()

    # Guardar estadísticas
    stats = {"total": total, "por_clase": conteo, "minimo_recomendado": MINIMO_POR_CLASE}
    with open("datos/scripts_dataset/estadisticas_dataset.json", "w") as f:
        json.dump(stats, f, indent=2)

    # Recomendaciones finales
    print("\n  RECOMENDACIONES:\n")
    clases_vacias   = [c for c in CLASES if conteo[c] == 0]
    clases_escasas  = [c for c in CLASES if 0 < conteo[c] < MINIMO_POR_CLASE]

    if clases_vacias:
        print(f"  ❌ Clases sin datos: {', '.join(clases_vacias)}")
        print(f"     → Graba clips propios o descarga más de UCF-Crime")

    if clases_escasas:
        print(f"  ⚠️  Clases con pocos clips: {', '.join(clases_escasas)}")
        print(f"     → Usa el prompt de datos para grabar más clips de estas clases")

    if total >= len(CLASES) * MINIMO_POR_CLASE:
        print(f"  ✅ Dataset listo para entrenar")
        print(f"\n  Siguiente paso:")
        print(f"     python entrenar_rlcnn.py")
    else:
        faltante = len(CLASES) * MINIMO_POR_CLASE - total
        print(f"\n  Necesitas aproximadamente {faltante} clips más antes de entrenar.")

    print()


if __name__ == "__main__":
    main()
