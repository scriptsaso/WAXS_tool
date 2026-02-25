import streamlit as st
import numpy as np
from pathlib import Path
from datetime import datetime
import re


from preprocess.background import subtract_sample_batch, plot_full_subtraction
from preprocess.io import load_linecut
from core.style import get_style


def background_tab():
    st.header("Background / Solvent Subtraction")

    # -----------------------------
    # helper: safe filename
    # -----------------------------
    def safe_name(s: str) -> str:
        s = s.strip().replace(" ", "_")
        return re.sub(r"[^A-Za-z0-9_\-\.]+", "", s)

    # ============================================================
    # SIDEBAR — FILE UPLOAD
    # ============================================================
    st.sidebar.header("Input files")

    sample_files = st.sidebar.file_uploader(
        "SAMPLE linecuts", type=["txt"], accept_multiple_files=True
    )
    solvent_files = st.sidebar.file_uploader(
        "SOLVENT linecuts", type=["txt"], accept_multiple_files=True
    )
    glass_files = st.sidebar.file_uploader(
        "GLASS linecuts", type=["txt"], accept_multiple_files=True
    )

    if not (sample_files and solvent_files and glass_files):
        st.info("Upload sample, solvent, and glass files.")
        return

    if not (len(sample_files) == len(solvent_files) == len(glass_files)):
        st.error("Sample / solvent / glass file counts must match.")
        return

    n = len(sample_files)


    # ============================================================
    # SIDEBAR — PLOT STYLE (GLOBAL)
    # ============================================================
    st.sidebar.subheader("Plot style")

    fig_w = st.sidebar.number_input("Figure width (in)", value=4.5, step=0.1, key="bg_fig_w")
    fig_h = st.sidebar.number_input("Figure height (in)", value=3.2, step=0.1, key="bg_fig_h")
    dpi = st.sidebar.number_input("DPI", value=300, step=10, key="bg_dpi")

    label_fs = st.sidebar.number_input("Label font size", value=9, step=1, key="bg_label_fs")
    tick_fs = st.sidebar.number_input("Tick font size", value=8, step=1, key="bg_tick_fs")
    legend_fs = st.sidebar.number_input("Legend font size", value=7, step=1, key="bg_legend_fs")
    text_fs = st.sidebar.number_input("Text font size", value=7, step=1, key="bg_text_fs")

    # Build ps dict (THIS was missing in your code)
    ps = {
        "fig_w": float(fig_w),
        "fig_h": float(fig_h),
        "dpi": int(dpi),
        "fs_label": int(label_fs),
        "fs_tick": int(tick_fs),
        "fs_leg": int(legend_fs),
        "fs_text": int(text_fs),
    }
    # Store globally for other tabs (e.g., tab_gl_fit)
    st.session_state["plot_style"] = ps



    # ============================================================
    # INIT PER-DATASET ARRAYS (ONCE)
    # ============================================================
    if "pr_s" not in st.session_state:
        st.session_state.pr_s = [0.65] * n

    if "pr_g" not in st.session_state:
        st.session_state.pr_g = [0.10] * n

    if "roi" not in st.session_state:
        st.session_state.roi = [None] * n

    # ============================================================
    # DATASET SELECTION SLIDER (VIEW CONTROL ONLY)
    # ============================================================
    idx = st.slider(
        "Select dataset",
        min_value=0,
        max_value=n - 1,
        value=0,
        step=1,
        key="bg_dataset_slider",
    )


    # ============================================================
    # SIDEBAR — PARAMETERS FOR SELECTED DATASET ONLY
    # ============================================================
    st.sidebar.header(f"Parameters for dataset {idx}")

    st.session_state.pr_s[idx] = st.sidebar.number_input(
        "Solvent scaling (pr_s)",
        value=float(st.session_state.pr_s[idx]),
        step=0.01,
        key=f"bg_pr_s_{idx}",
    )

    st.session_state.pr_g[idx] = st.sidebar.number_input(
        "Glass scaling (pr_g)",
        value=float(st.session_state.pr_g[idx]),
        step=0.01,
        key=f"bg_pr_g_{idx}",
    )

    # ROI (per-dataset)
    use_roi = st.sidebar.checkbox(
        "Apply ROI",
        value=st.session_state.roi[idx] is not None,
        key=f"bg_use_roi_{idx}",
    )

    if use_roi:
        x_ref, _ = load_linecut(sample_files[idx])

        roi_min = st.sidebar.number_input(
            "ROI min (x)",
            value=float(x_ref.min()) if st.session_state.roi[idx] is None else float(st.session_state.roi[idx][0]),
            key=f"bg_roi_min_{idx}",
        )
        roi_max = st.sidebar.number_input(
            "ROI max (x)",
            value=float(x_ref.max()) if st.session_state.roi[idx] is None else float(st.session_state.roi[idx][1]),
            key=f"bg_roi_max_{idx}",
        )

        st.session_state.roi[idx] = (roi_min, roi_max)
    else:
        st.session_state.roi[idx] = None


    # ============================================================
    # COMPUTE ALL DATASETS (ARRAY-CONSISTENT BACKEND CALL)
    # ============================================================
    results = subtract_sample_batch(
        sample_files=sample_files,
        solvent_files=solvent_files,
        glass_files=glass_files,
        pr_s=st.session_state.pr_s,
        pr_g=st.session_state.pr_g,
        roi=st.session_state.roi,
    )
    st.session_state["bg_results"] = results
    st.session_state["bg_ready"] = True
    st.session_state["bg_idx"] = idx

    # ============================================================
    # MAIN — SHOW ONLY SELECTED DATASET
    # ============================================================
    res = results[idx]

    st.subheader(res["label"])

    style = get_style()

    fig = plot_full_subtraction(
        x=res["x"],
        y_sample=res["y_sample"],
        y_solvent=res["y_solvent"],
        y_glass=res["y_glass"],
        y_sub=res["y_sub"],
        pr_s=res["pr_s"],
        pr_g=res["pr_g"],
        style=style,
        title=res["label"],
    )

    st.pyplot(fig)
    # ============================================================
    # SAVE BUTTON (manual save only)
    # ============================================================
    if st.button("Save plot", key=f"bg_save_plot_{idx}"):
        out_dir = Path("outputs") / "background_subtraction"
        out_dir.mkdir(parents=True, exist_ok=True)

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = Path(res["label"]).stem  # removes .txt if still present
        fname = (
            f"{safe_name(base)}"
            f"_prS{res['pr_s']:.3f}_prG{res['pr_g']:.3f}.png"
        )

        fpath = out_dir / fname

        fig.savefig(fpath, dpi=style.dpi, bbox_inches="tight")
        st.success(f"Saved: {fpath}")
