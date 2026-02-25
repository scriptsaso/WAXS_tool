from __future__ import annotations

import io
from typing import Callable, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt

from core.style import PlotStyle
from core.fit_models import gaussian, lorentzian


def make_fit_figure(
    *,
    kind: str,
    model_func: Callable[[np.ndarray, np.ndarray], np.ndarray],
    pfit: np.ndarray,
    xfit: np.ndarray,
    yfit: np.ndarray,
    yhat: np.ndarray,
    r2: float,
    resid_scale: float,
    style: PlotStyle,
    title: Optional[str] = None,
) -> Tuple[plt.Figure, bytes]:
    """
    Create a two-panel fit figure (fit + residuals) and return (fig, png_bytes).
    """
    fig = plt.figure(figsize=(style.fig_w, style.fig_h), dpi=style.dpi)
    frame1 = fig.add_axes((0.12, 0.34, 0.82, 0.60))
    frame2 = fig.add_axes((0.12, 0.12, 0.82, 0.18))

    offset = float(pfit[0])

    frame1.plot(xfit, yfit - offset, "k.", label="data", markersize=3)

    xx = np.linspace(float(np.min(xfit)), float(np.max(xfit)), 1200)
    yy_total = model_func(pfit, xx) - offset
    frame1.plot(xx, yy_total, "r--", label="total fit", linewidth=1.2)

    if kind == "gaussian":
        frame1.plot(xx, gaussian(xx, pfit[1], pfit[2], pfit[3]), label="gaussian")
        amp = abs(float(pfit[1]))
    elif kind == "lorentzian":
        frame1.plot(xx, lorentzian(xx, pfit[1], pfit[2], pfit[3]), label="lorentzian")
        amp = abs(float(pfit[1]))
    else:
        frame1.plot(xx, gaussian(xx, pfit[1], pfit[2], pfit[3]), label="gauss1")
        frame1.plot(xx, lorentzian(xx, pfit[4], pfit[5], pfit[6]), label="lorentz1")
        amp = max(abs(float(pfit[1])), abs(float(pfit[4])))

    frame1.set_ylabel("Intensity (a.u.)", fontsize=style.fs_label)
    # if title is not None:
        # frame1.set_title(title, fontsize=style.fs_label)

    frame1.legend(fontsize=style.fs_leg)
    frame1.tick_params(axis="y", labelsize=style.fs_tick)
    frame1.tick_params(axis="x", bottom=False, labelbottom=False)

    frame1.text(
        0.15,
        0.85,
        f"R$^2$ = {float(r2):.4f}",
        fontsize=style.fs_text,
        transform=frame1.transAxes,
    )

    frame2.plot(xfit, np.zeros_like(xfit), "b:", linewidth=1)
    frame2.plot(xfit, (yhat - yfit), "r.", markersize=2)

    amp = max(float(amp), 1e-12)
    frame2.set_ylim(-float(resid_scale) * amp, float(resid_scale) * amp)
    frame2.set_xlabel("q", fontsize=style.fs_label)
    frame2.tick_params(axis="both", labelsize=style.fs_tick)

    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=style.dpi, bbox_inches="tight")
    png_bytes = buf.getvalue()
    return fig, png_bytes
