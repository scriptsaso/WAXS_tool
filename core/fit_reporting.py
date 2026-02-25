from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, Sequence

from core.fit_metrics import fwhm_gaussian, fwhm_lorentzian


def append_fit_to_csv(
    *,
    out_dir: Path,
    file_base: str,
    kind: str,
    fit_low: float,
    fit_high: float,
    r2: float,
    names: Sequence[str],
    pfit: Sequence[float],
    perr: Sequence[float],
    scale: int = 1000,  # q-range key precision
) -> Path:
    """
    Upsert + dedupe:
    - Unique key: (file, model, q_lo, q_hi) where q_lo=int(round(fit_low*scale))
    - If a key repeats, keep the latest row (overwrite).
    - Always rewrite the CSV -> duplicates are removed.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "fit_results.csv"

    model_label_map = {
        "gaussian": "Gaussian",
        "lorentzian": "Lorentzian",
        "gl": "Gauss+Lorentz",
    }
    model_label = model_label_map.get(kind, kind)

    header = [
        "file",
        "model",
        "fit_low",
        "fit_high",
        "r2",
        "offset",
        "offset_err",
        "a_g",
        "a_g_err",
        "x0_g",
        "x0_g_err",
        "sigma_g",
        "sigma_g_err",
        "a_l",
        "a_l_err",
        "x0_l",
        "x0_l_err",
        "gamma_l",
        "gamma_l_err",
        "fwhm_g",
        "fwhm_g_err",
        "fwhm_l",
        "fwhm_l_err",
    ]

    if kind == "gaussian":
        name_map = {"offset": "offset", "amp": "a_g", "x0": "x0_g", "sigma": "sigma_g"}
    elif kind == "lorentzian":
        name_map = {"offset": "offset", "amp": "a_l", "x0": "x0_l", "gamma": "gamma_l"}
    else:
        name_map = {
            "offset": "offset",
            "a_g": "a_g",
            "x0_g": "x0_g",
            "sigma_g": "sigma_g",
            "a_l": "a_l",
            "x0_l": "x0_l",
            "gamma_l": "gamma_l",
        }

    # --- build new row ---
    values: Dict[str, Any] = {h: "" for h in header}
    values.update({
        "file": file_base,
        "model": model_label,
        "fit_low": float(fit_low),
        "fit_high": float(fit_high),
        "r2": float(r2),
    })

    for n, v, e in zip(names, pfit, perr):
        if n in name_map:
            key = name_map[n]
            values[key] = float(v)
            values[f"{key}_err"] = float(e)

    # FWHM
    if values["sigma_g"] != "":
        sg = float(values["sigma_g"])
        sg_e = float(values["sigma_g_err"]) if values["sigma_g_err"] != "" else None
        fg, fg_e = fwhm_gaussian(sg, sg_e)
        values["fwhm_g"] = fg
        values["fwhm_g_err"] = "" if fg_e is None else fg_e

    if values["gamma_l"] != "":
        ga = float(values["gamma_l"])
        ga_e = float(values["gamma_l_err"]) if values["gamma_l_err"] != "" else None
        fl, fl_e = fwhm_lorentzian(ga, ga_e)
        values["fwhm_l"] = fl
        values["fwhm_l_err"] = "" if fl_e is None else fl_e

    # --- keying on integer q-range ---
    def make_key(file_: str, model_: str, lo: float, hi: float) -> tuple:
        q_lo = int(round(float(lo) * scale))
        q_hi = int(round(float(hi) * scale))
        return (str(file_), str(model_), q_lo, q_hi)

    new_key = make_key(file_base, model_label, fit_low, fit_high)

    # --- load existing, dedupe into dict (keep last) ---
    row_map: Dict[tuple, Dict[str, Any]] = {}

    if csv_path.exists():
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            r = csv.DictReader(f)
            for row in r:
                try:
                    k = make_key(
                        row.get("file", ""),
                        row.get("model", ""),
                        float(row.get("fit_low", "nan")),
                        float(row.get("fit_high", "nan")),
                    )
                except Exception:
                    # if a corrupted row exists, skip it
                    continue
                row_map[k] = row  # overwrite => keeps last occurrence

    # upsert new row
    row_map[new_key] = {h: values.get(h, "") for h in header}

    # --- rewrite CSV (no duplicates) ---
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for k in row_map:
            w.writerow({h: row_map[k].get(h, "") for h in header})

    return csv_path
