"""Marcador de compatibilidad UniRig/T4; no implementa ni incluye FlashAttention CUDA.

El módulo proporciona solamente el subpaquete MHA definido en
``flash_attn.modules.mha`` para los caminos de UniRig que pueden ejecutarse con
PyTorch SDPA. No debe añadirse al PYTHONPATH del entorno TRELLIS.
"""

__version__ = "0.0.0-trellis-t4-sdpa"
