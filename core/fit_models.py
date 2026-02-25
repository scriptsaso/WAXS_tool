import numpy as np


def gaussian(x: np.ndarray, a: float, x0: float, sigma: float) -> np.ndarray:
    return a * np.exp(-((x - x0) ** 2) / (2.0 * sigma ** 2))


def lorentzian(x: np.ndarray, a: float, x0: float, gamma: float) -> np.ndarray:
    return a * (gamma ** 2) / ((x - x0) ** 2 + gamma ** 2)


def build_model(kind: str):
    """
    Returns (func, n_params, param_names)

    Conventions:
    - All models include an additive offset as the FIRST parameter: p[0] = offset
    - Remaining parameters are model-specific.
    """
    kind = kind.lower().strip()

    if kind == "gaussian":
        # p = [offset, a, x0, sigma]
        def f(p, x):
            return p[0] + gaussian(x, p[1], p[2], p[3])

        return f, 4, ["offset", "a_g", "x0_g", "sigma_g"]

    if kind == "lorentzian":
        # p = [offset, a, x0, gamma]
        def f(p, x):
            return p[0] + lorentzian(x, p[1], p[2], p[3])

        return f, 4, ["offset", "a_l", "x0_l", "gamma_l"]

    if kind in {"gauss+lorentz", "gaussian+lorentzian", "gl"}:
        # p = [offset, a_g, x0_g, sigma_g, a_l, x0_l, gamma_l]
        def f(p, x):
            return p[0] + gaussian(x, p[1], p[2], p[3]) + lorentzian(x, p[4], p[5], p[6])

        return f, 7, ["offset", "a_g", "x0_g", "sigma_g", "a_l", "x0_l", "gamma_l"]

    raise ValueError(f"Unknown model kind: {kind}")
