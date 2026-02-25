from __future__ import annotations

from pathlib import Path
import re
from typing import Optional

import pandas as pd


_TEMP_RE = re.compile(r"(\d{2})$")


def parse_temperature_from_file_stem(file_stem: str) -> Optional[int]:
    """
    Extract temperature from the last two digits of the filename stem.
    Example: '..._10' -> 10
    """
    m = _TEMP_RE.search(file_stem)
    if not m:
        return None
    return int(m.group(1))


def load_all_fit_results(outputs_dir: Path = Path("outputs") / "gl_fit") -> pd.DataFrame:
    """
    Load all fit_results.csv files under outputs/gl_fit/q*/fit_results.csv
    and concatenate them into one DataFrame, adding:
      - q_range (folder name, e.g., 'q1770-1950')
      - temperature (parsed from file)
    """
    csv_paths = sorted(outputs_dir.glob("q*/fit_results.csv"))
    frames = []

    for p in csv_paths:
        df = pd.read_csv(p)
        df["q_range"] = p.parent.name

        # 'file' column is your file_base (stem)
        df["temperature"] = df["file"].astype(str).apply(parse_temperature_from_file_stem)
        frames.append(df)

    if not frames:
        return pd.DataFrame()

    out = pd.concat(frames, ignore_index=True)
    return out
