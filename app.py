"""NCKH TUD65 Football Analytics Platform — Thin Pre-Compiled Entrypoint."""
import streamlit as st

st.set_page_config(
    page_title="NCKH TUD65 - Football Analytics & Big Data Platform",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

import app_core

app_core.run_app()
