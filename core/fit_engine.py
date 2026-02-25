import numpy as np
from scipy.optimize import least_squares


def fit_least_squares(model_func, p0, x, y):
    """
    Least-squares fit with covariance estimate similar to your manual code.
    Returns:
        pfit, perr, yhat, residuals
    """

    def residuals_fn(p):
        return model_func(p, x) - y

    res = least_squares(residuals_fn, x0=np.asarray(p0, dtype=float))
    pfit = res.x

    # Predicted
    yhat = model_func(pfit, x)
    r = yhat - y

    # Covariance estimate (approx)
    # J^T J inverse scaled by reduced chi^2
    m = len(y)
    n = len(pfit)
    if m > n and res.jac is not None:
        J = res.jac
        try:
            JTJ_inv = np.linalg.inv(J.T @ J)
            s_sq = np.sum(r ** 2) / (m - n)
            pcov = JTJ_inv * s_sq
            perr = np.sqrt(np.abs(np.diag(pcov)))
        except np.linalg.LinAlgError:
            perr = np.zeros_like(pfit)
    else:
        perr = np.zeros_like(pfit)

    return pfit, perr, yhat, r


def r2_score(y, yhat):
    """
    Standard R^2.
    """
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return 1.0 - ss_res / ss_tot if ss_tot != 0 else np.nan
