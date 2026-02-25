import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional
from typing import Optional
from core.style import PlotStyle  # NEW
from pathlib import Path


def select_roi(
    x: np.ndarray,
    y: np.ndarray,
    x_min: float,
    x_max: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Select region of interest (ROI) from a 1D linecut.
    """
    mask = (x > x_min) & (x < x_max)
    return x[mask], y[mask]


def subtract_sample_batch(
    sample_files,
    solvent_files,
    glass_files,
    pr_s: List[float],
    pr_g: List[float],
    roi: List[Optional[Tuple[float, float]]],
):
    """
    Computes subtraction ONCE:
    y_sub = y_s - (y_sol - pr_s[i]*y_g) - pr_g[i]*y_g
    """
    from preprocess.io import load_linecut

    results = []

    for i, (sf, solf, gf) in enumerate(zip(sample_files, solvent_files, glass_files)):
        x_s, y_s = load_linecut(sf)
        _, y_sol = load_linecut(solf)
        _, y_g = load_linecut(gf)

        roi_i = roi[i]
        if roi_i is not None:
            x_min, x_max = roi_i
            mask = (x_s > x_min) & (x_s < x_max)

            x_s = x_s[mask]
            y_s = y_s[mask]
            y_sol = y_sol[mask]
            y_g = y_g[mask]

        y_sub = y_s - (y_sol - pr_s[i] * y_g) - pr_g[i] * y_g

        results.append({
            "label": Path(sf.name).stem,
            "x": x_s,
            "y_sample": y_s,
            "y_solvent": y_sol,
            "y_glass": y_g,
            "y_sub": y_sub,
            "pr_s": pr_s[i],
            "pr_g": pr_g[i],
        })

    return results


def plot_full_subtraction(
    x: np.ndarray,
    y_sample: np.ndarray,
    y_solvent: np.ndarray,
    y_glass: np.ndarray,
    y_sub: np.ndarray,
    pr_s: float,
    pr_g: float,
    style: PlotStyle,
    title: Optional[str] = None,
):
    """
    Plot ONLY. No subtraction is computed here.
    """
    fig, ax = plt.subplots(figsize=(style.fig_w, style.fig_h), dpi=style.dpi)

    ax.plot(x, y_sample, "k", label="raw sample")
    ax.plot(x, y_solvent, "r", label="raw solvent")
    ax.plot(x, y_glass, "g", label="raw glass")

    ax.plot(x, y_solvent - pr_s * y_glass, "r--", label="only solvent")
    ax.plot(x, y_sub, "b", label="only data")

    ax.set_xlabel("q", fontsize=style.fs_label)
    ax.set_ylabel("Intensity (a.u.)", fontsize=style.fs_label)

    if title is not None:
        ax.set_title(title, fontsize=style.fs_label)

    ax.tick_params(axis="both", labelsize=style.fs_tick)
    ax.legend(fontsize=style.fs_leg)

    fig.tight_layout()
    return fig