from __future__ import annotations

import numpy as np
from typing import Tuple, Optional


def d_from_q(q: float, q_err: Optional[float] = None) -> Tuple[float, Optional[float]]:
    """
    Convert q (1/Å) to d (Å): d = 2π/q.
    Uncertainty propagation: σ_d = (2π/q^2) σ_q
    """
    q = float(q)
    d = 2.0 * np.pi / q

    if q_err is None:
        return d, None

    q_err = float(q_err)
    d_err = (2.0 * np.pi / (q * q)) * abs(q_err)
    return d, d_err
