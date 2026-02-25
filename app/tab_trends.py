import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from pathlib import Path

from core.style import get_style
from core.fit_results_io import load_all_fit_results
from core.peak_math import d_from_q


def _plot_scatter_with_err(x, y, yerr, xlabel, ylabel, style, title=None):
    fig, ax = plt.subplots(figsize=(style.fig_w, style.fig_h), dpi=style.dpi)

    if yerr is None:
        ax.scatter(x, y)
    else:
        ax.errorbar(x, y, yerr=yerr, fmt="o", capsize=3)

    ax.set_xlabel(xlabel, fontsize=style.fs_label)
    ax.set_ylabel(ylabel, fontsize=style.fs_label)
    if title:
        ax.set_title(title, fontsize=style.fs_label)

    ax.tick_params(axis="both", labelsize=style.fs_tick)
    fig.tight_layout()
    return fig


def trends_tab():
    st.header("Fit Trends (Temperature Series)")

    style = get_style()
    df = load_all_fit_results(Path("outputs") / "gl_fit")

    if df.empty:
        st.info("No fit_results.csv found under outputs/gl_fit/q*/. Run fits first.")
        return

    # Drop rows where temperature could not be parsed
    bad = df["temperature"].isna().sum()
    if bad > 0:
        st.warning(f"{bad} row(s) have no temperature parsed from filename (last two digits).")

    # Sidebar filters
    st.sidebar.header("Trend selection")

    q_ranges = sorted(df["q_range"].dropna().unique().tolist())
    q_sel = st.sidebar.selectbox("q-range folder", q_ranges, index=0)

    dfq = df[df["q_range"] == q_sel].copy()
    dfq = dfq.dropna(subset=["temperature"])
    if dfq.empty:
        st.error("Selected q-range has no rows with valid temperature.")
        return

    models = sorted(dfq["model"].dropna().unique().tolist())
    model_sel = st.sidebar.selectbox("Model", models, index=0)

    dff = dfq[dfq["model"] == model_sel].copy()
    dff = dff.sort_values("temperature")

    # Component logic
    has_g = "a_g" in dff.columns and dff["a_g"].notna().any()
    has_l = "a_l" in dff.columns and dff["a_l"].notna().any()

    comp_options = []
    if has_g:
        comp_options.append("Gaussian component")
    if has_l:
        comp_options.append("Lorentzian component")

    if len(comp_options) == 0:
        st.error("No Gaussian/Lorentzian component columns found in CSV.")
        return

    comp_sel = st.sidebar.selectbox("Component", comp_options, index=0)

    if comp_sel == "Gaussian component":
        amp_col, amp_err_col = "a_g", "a_g_err"
        q_col, q_err_col = "x0_g", "x0_g_err"
        fwhm_col, fwhm_err_col = "fwhm_g", "fwhm_g_err"
        width_label = "FWHM_G"
    else:
        amp_col, amp_err_col = "a_l", "a_l_err"
        q_col, q_err_col = "x0_l", "x0_l_err"
        fwhm_col, fwhm_err_col = "fwhm_l", "fwhm_l_err"
        width_label = "FWHM_L"

    # Prepare x axis
    x = dff["temperature"].astype(float).to_numpy()

    tabs = st.tabs(["Offset", "Intensity", "q-center", "d-spacing", "FWHM", "Data table"])

    with tabs[0]:
        y = dff["offset"].astype(float).to_numpy()
        yerr = dff["offset_err"].astype(float).to_numpy() if "offset_err" in dff.columns else None
        fig = _plot_scatter_with_err(x, y, yerr, "Temperature (°C)", "Offset", style, title=f"{q_sel} | {model_sel}")
        st.pyplot(fig)

    with tabs[1]:
        y = dff[amp_col].astype(float).to_numpy()
        yerr = dff[amp_err_col].astype(float).to_numpy() if amp_err_col in dff.columns else None
        fig = _plot_scatter_with_err(x, y, yerr, "Temperature (°C)", "Intensity (amplitude)", style, title=f"{q_sel} | {model_sel} | {comp_sel}")
        st.pyplot(fig)

    with tabs[2]:
        y = dff[q_col].astype(float).to_numpy()
        yerr = dff[q_err_col].astype(float).to_numpy() if q_err_col in dff.columns else None
        fig = _plot_scatter_with_err(x, y, yerr, "Temperature (°C)", "q ($\AA^{-1}$)", style, title=f"{q_sel} | {model_sel} | {comp_sel}")
        st.pyplot(fig)

    with tabs[3]:
        q = dff[q_col].astype(float).to_numpy()
        qerr = dff[q_err_col].astype(float).to_numpy() if q_err_col in dff.columns else None

        d_list = []
        derr_list = [] if qerr is not None else None

        if qerr is None:
            for qi in q:
                di, _ = d_from_q(qi, None)
                d_list.append(di)
        else:
            for qi, qe in zip(q, qerr):
                di, de = d_from_q(qi, qe)
                d_list.append(di)
                derr_list.append(de)

        y = np.asarray(d_list, dtype=float)
        yerr = np.asarray(derr_list, dtype=float) if derr_list is not None else None

        fig = _plot_scatter_with_err(x, y, yerr, "Temperature (°C)", "d (Å)", style, title=f"{q_sel} | {model_sel} | {comp_sel}")
        st.pyplot(fig)

    with tabs[4]:
        y = dff[fwhm_col].astype(float).to_numpy()
        yerr = dff[fwhm_err_col].astype(float).to_numpy() if fwhm_err_col in dff.columns else None
        fig = _plot_scatter_with_err(x, y, yerr, "Temperature (°C)", f"{width_label} (q units)", style, title=f"{q_sel} | {model_sel} | {comp_sel}")
        st.pyplot(fig)

    with tabs[5]:
        cols = ["file", "temperature", "model", "fit_low", "fit_high", "r2", "offset", amp_col, q_col, fwhm_col]
        cols = [c for c in cols if c in dff.columns]
        st.dataframe(dff[cols])
