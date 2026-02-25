from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


_GAUSS_FWHM_FACTOR = 2.0 * np.sqrt(2.0 * np.log(2.0))


def fwhm_gaussian(sigma: float, sigma_err: Optional[float] = None) -> Tuple[float, Optional[float]]:
    f = _GAUSS_FWHM_FACTOR * float(sigma)
    fe = None if sigma_err is None else _GAUSS_FWHM_FACTOR * float(sigma_err)
    return f, fe


def fwhm_lorentzian(gamma: float, gamma_err: Optional[float] = None) -> Tuple[float, Optional[float]]:
    f = 2.0 * float(gamma)
    fe = None if gamma_err is None else 2.0 * float(gamma_err)
    return f, fe
