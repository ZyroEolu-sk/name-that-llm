"""Atribución de autor con ocho capas distribuidas de Qwen3-32B."""

from pathlib import Path

# Los módulos de evaluación que acompañan a la entrega comparten este paquete.
modulos_entrega = Path(__file__).resolve().parents[3] / "Proyecto/arquitectura/atribucion"
if modulos_entrega.is_dir():
    __path__.append(str(modulos_entrega))

EPOCAS = 11
