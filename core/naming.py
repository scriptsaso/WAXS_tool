from __future__ import annotations

import re
from pathlib import Path


def safe_name(s: str) -> str:
    s = s.strip().replace(" ", "_")
    return re.sub(r"[^A-Za-z0-9_\-\.]+", "", s)


def base_label(label: str) -> str:
    return Path(label).stem


def range_folder(fit_low: float, fit_high: float, scale: int = 1000) -> str:
    q_lo = int(round(float(fit_low) * scale))
    q_hi = int(round(float(fit_high) * scale))
    return f"q{q_lo}-{q_hi}"
