"""Funciones auxiliares para guardar gráficas de ejemplos."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


def ensure_output_dir(path: str | Path = "outputs") -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_current_figure(filename: str, out_dir: str | Path = "outputs", dpi: int = 160) -> Path:
    out = ensure_output_dir(out_dir)
    target = out / filename
    plt.tight_layout()
    plt.savefig(target, dpi=dpi)
    plt.close()
    return target
