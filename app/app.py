import streamlit as st

from tab_background import background_tab
from tab_gl_fit import gl_fit_tab
from tab_trends import trends_tab

st.set_page_config(
    page_title="GL Fit – WAXS Toolkit",
    layout="wide",
)

st.title("GL Fit – WAXS Analysis Toolkit")

tab_bg, tab_fit, tab_trends= st.tabs(
    ["Background / Solvent Subtraction", "Gaussian–Lorentzian Fit", "Trends"]
)

with tab_bg:
    background_tab()

with tab_fit:
    gl_fit_tab()

with tab_trends:
    trends_tab()
