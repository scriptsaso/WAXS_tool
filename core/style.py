from __future__ import annotations

from dataclasses import dataclass
import streamlit as st


@dataclass(frozen=True)
class PlotStyle:
    fig_w: float = 4.5
    fig_h: float = 3.2
    dpi: int = 300
    fs_label: int = 9
    fs_tick: int = 8
    fs_leg: int = 7
    fs_text: int = 7


STYLE_SESSION_KEY = "plot_style"


def init_style(default: PlotStyle | None = None) -> None:
    if default is None:
        default = PlotStyle()
    if STYLE_SESSION_KEY not in st.session_state:
        st.session_state[STYLE_SESSION_KEY] = default


def get_style() -> PlotStyle:
    init_style()
    style = st.session_state[STYLE_SESSION_KEY]
    if isinstance(style, PlotStyle):
        return style
    # Backward compatibility if a dict leaked into session_state
    return PlotStyle(**style)
