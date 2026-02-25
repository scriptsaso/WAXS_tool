import numpy as np
import streamlit as st
from pathlib import Path

from core.fit_models import build_model
from core.fit_engine import fit_least_squares, r2_score
from core.style import get_style

from core.naming import safe_name, base_label, range_folder
from core.fit_reporting import append_fit_to_csv
from core.fit_metrics import fwhm_gaussian, fwhm_lorentzian
from core.fit_plot import make_fit_figure


def gl_fit_tab():
    st.header("Gaussian–Lorentzian Fit")

    if not st.session_state.get("bg_results"):
        st.warning("Run background subtraction in Tab 1 first to generate results.")
        return

    results = st.session_state["bg_results"]
    n = len(results)
    style = get_style()

    if "fit_state" not in st.session_state:
        st.session_state.fit_state = {}

    idx = st.slider(
        "Select dataset",
        0,
        n - 1,
        int(st.session_state.get("bg_idx", 0)),
        1,
        key="fit_dataset_slider",
    )
    st.session_state["bg_idx"] = idx

    res = results[idx]
    x = np.asarray(res["x"], dtype=float)
    y = np.asarray(res["y_sub"], dtype=float)

    st.subheader(res["label"])

    model_kind = st.selectbox(
        "Model",
        ["Gaussian", "Lorentzian", "Gauss+Lorentz (1+1 peak)"],
        index=2,
        key=f"fit_model_{idx}",
    )

    if model_kind == "Gaussian":
        kind = "gaussian"
    elif model_kind == "Lorentzian":
        kind = "lorentzian"
    else:
        kind = "gl"

    model_func, n_params, names = build_model(kind)

    state_key = (idx, kind)
    if state_key not in st.session_state.fit_state:
        st.session_state.fit_state[state_key] = {
            "pfit": None,
            "perr": None,
            "r2": None,
            "fit_low": float(x.min()),
            "fit_high": float(x.max()),
            "fig_png": None,
        }

    fit_low = st.number_input(
        "fit_low",
        value=float(st.session_state.fit_state[state_key]["fit_low"]),
        key=f"fit_low_{idx}_{kind}",
    )
    fit_high = st.number_input(
        "fit_high",
        value=float(st.session_state.fit_state[state_key]["fit_high"]),
        key=f"fit_high_{idx}_{kind}",
    )

    st.session_state.fit_state[state_key]["fit_low"] = float(fit_low)
    st.session_state.fit_state[state_key]["fit_high"] = float(fit_high)

    mask = (x > fit_low) & (x < fit_high)
    xfit = x[mask]
    yfit = y[mask]

    if xfit.size < 10:
        st.error("Fit range too small (need more points).")
        return

    st.markdown("### Initial parameters")

    prev = st.session_state.fit_state[state_key]["pfit"]
    amp_guess = float(np.max(yfit) - np.min(yfit))
    x0_guess = float(xfit[np.argmax(yfit)])
    w_guess = float((fit_high - fit_low) / 30.0) if (fit_high > fit_low) else 0.1
    w_guess = max(w_guess, 1e-6)

    offset_default = float(prev[0]) if prev is not None else float(np.median(yfit))
    offset0 = st.number_input(
        "offset",
        value=offset_default,
        step=1.0,
        key=f"fit_offset_{idx}_{kind}",
    )

    if kind == "gaussian":
        amp0 = st.number_input(
            "amp",
            value=float(prev[1]) if prev is not None else amp_guess,
            step=1.0,
            key=f"fit_amp_{idx}_{kind}",
        )
        x00 = st.number_input(
            "center x0",
            value=float(prev[2]) if prev is not None else x0_guess,
            step=0.0001,
            format="%.4f",
            key=f"fit_x0_{idx}_{kind}",
        )
        w0 = st.number_input(
            "sigma",
            value=max(1e-6, abs(float(prev[3]))) if prev is not None else w_guess,
            step=0.001,
            min_value=1e-6,
            key=f"fit_w_{idx}_{kind}",
        )
        p0 = [offset0, amp0, x00, w0]

    elif kind == "lorentzian":
        amp0 = st.number_input(
            "amp",
            value=float(prev[1]) if prev is not None else amp_guess,
            step=1.0,
            key=f"fit_amp_{idx}_{kind}",
        )
        x00 = st.number_input(
            "center x0",
            value=float(prev[2]) if prev is not None else x0_guess,
            step=0.0001,
            format="%.4f",
            key=f"fit_x0_{idx}_{kind}",
        )
        w0 = st.number_input(
            "gamma",
            value=max(1e-6, abs(float(prev[3]))) if prev is not None else w_guess,
            step=0.001,
            min_value=1e-6,
            key=f"fit_w_{idx}_{kind}",
        )
        p0 = [offset0, amp0, x00, w0]

    else:
        st.markdown("#### Gaussian component")
        amp_g0 = st.number_input(
            "amp_g",
            value=float(prev[1]) if prev is not None else 0.6 * amp_guess,
            step=1.0,
            key=f"fit_amp_g_{idx}",
        )
        x0_g0 = st.number_input(
            "x0_g",
            value=float(prev[2]) if prev is not None else x0_guess,
            step=0.0001,
            format="%.4f",
            key=f"fit_x0_g_{idx}",
        )
        sig0 = st.number_input(
            "sigma_g",
            value=max(1e-6, abs(float(prev[3]))) if prev is not None else w_guess,
            step=0.001,
            min_value=1e-6,
            key=f"fit_sig_g_{idx}",
        )

        st.markdown("#### Lorentzian component")
        amp_l0 = st.number_input(
            "amp_l",
            value=float(prev[4]) if prev is not None else 0.4 * amp_guess,
            step=1.0,
            key=f"fit_amp_l_{idx}",
        )
        x0_l0 = st.number_input(
            "x0_l",
            value=float(prev[5]) if prev is not None else x0_guess,
            step=0.0001,
            format="%.4f",
            key=f"fit_x0_l_{idx}",
        )
        gam0 = st.number_input(
            "gamma_l",
            value=max(1e-6, abs(float(prev[6]))) if prev is not None else w_guess,
            step=0.001,
            min_value=1e-6,
            key=f"fit_gam_l_{idx}",
        )

        p0 = [offset0, amp_g0, x0_g0, sig0, amp_l0, x0_l0, gam0]

    resid_scale = st.number_input(
        "Residual y-limit scale (fraction of amplitude)",
        value=0.2,
        step=0.05,
        min_value=0.01,
        max_value=2.0,
        key=f"fit_resid_scale_{idx}_{kind}",
    )

    if st.button("Run fit", key=f"run_fit_{idx}_{kind}"):
        pfit, perr, yhat, resid = fit_least_squares(model_func, p0, xfit, yfit)
        r2 = r2_score(yfit, yhat)

        st.session_state.fit_state[state_key]["pfit"] = list(map(float, pfit))
        st.session_state.fit_state[state_key]["perr"] = list(map(float, perr))
        st.session_state.fit_state[state_key]["r2"] = float(r2)

        base = base_label(res["label"])
        file_base = safe_name(base)

        out_dir = Path("outputs") / "gl_fit" / range_folder(fit_low, fit_high)

        csv_path = append_fit_to_csv(
            out_dir=out_dir,
            file_base=file_base,
            kind=kind,
            fit_low=float(fit_low),
            fit_high=float(fit_high),
            r2=float(r2),
            names=list(names),
            pfit=list(map(float, pfit)),
            perr=list(map(float, perr)),
        )
        st.caption(f"Fit appended to: {csv_path}")

        fig, png_bytes = make_fit_figure(
            kind=kind,
            model_func=model_func,
            pfit=np.asarray(pfit, dtype=float),
            xfit=xfit,
            yfit=yfit,
            yhat=yhat,
            r2=float(r2),
            resid_scale=float(resid_scale),
            style=style,
            title=res["label"],
        )
        st.pyplot(fig)
        st.session_state.fit_state[state_key]["fig_png"] = png_bytes

        st.markdown("### Fit parameters")
        for name, val, err in zip(names, pfit, perr):
            st.write(f"{name}: {float(val):.6g} ± {float(err):.3g}")

        if kind == "gaussian":
            f, _ = fwhm_gaussian(float(pfit[3]))
            st.write(f"FWHM (Gaussian): {f:.6g}")
        elif kind == "lorentzian":
            f, _ = fwhm_lorentzian(float(pfit[3]))
            st.write(f"FWHM (Lorentzian): {f:.6g}")
        else:
            fg, _ = fwhm_gaussian(float(pfit[3]))
            fl, _ = fwhm_lorentzian(float(pfit[6]))
            st.write(f"FWHM_G (Gaussian component): {fg:.6g}")
            st.write(f"FWHM_L (Lorentzian component): {fl:.6g}")

    if st.button("Save fit plot", key=f"fit_save_plot_{idx}_{kind}"):
        png = st.session_state.fit_state[state_key].get("fig_png", None)
        if png is None:
            st.error("No cached fit plot found. Run fit first.")
        else:
            fit_low_saved = float(st.session_state.fit_state[state_key]["fit_low"])
            fit_high_saved = float(st.session_state.fit_state[state_key]["fit_high"])

            out_dir = Path("outputs") / "gl_fit" / range_folder(fit_low_saved, fit_high_saved)
            out_dir.mkdir(parents=True, exist_ok=True)

            base = base_label(res["label"])
            fname = f"{safe_name(base)}.png"
            fpath = out_dir / fname

            with open(fpath, "wb") as f:
                f.write(png)

            st.success(f"Saved: {fpath}")

    last = st.session_state.fit_state[state_key]["pfit"]
    if last is not None:
        st.caption(f"Stored fit exists for dataset {idx} ({kind}).")
