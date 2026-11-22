"""Load the shared dashboard stylesheet."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

_STYLESHEET = Path(__file__).with_name("theme.css")


def inject_theme() -> None:
    stylesheet = _STYLESHEET.read_text(encoding="utf-8")
    st.markdown(f"<style>{stylesheet}</style>", unsafe_allow_html=True)
