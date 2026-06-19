from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np


@dataclass
class OptimizationResult:
    """Resultado comun para los metodos de la libreria."""

    x: Any
    fun: float
    nit: int
    success: bool
    message: str = ""
    history: List[Any] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)


def as_array(x: Any) -> np.ndarray:
    """Convierte x en vector de tipo float."""
    return np.asarray(x, dtype=float)


def rng_from_seed(seed: Optional[int] = None) -> np.random.Generator:
    return np.random.default_rng(seed)
