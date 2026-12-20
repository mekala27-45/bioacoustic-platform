"""Offer the browser editor without uploading an audio file to Streamlit."""

import streamlit as st

from soundline.build import render

st.title("Soundline")
st.write(
    "Download the editor and open it in a browser. Start with the synthetic "
    "listening exercise or choose a local 16-bit PCM WAV of up to one minute."
)
st.download_button("Download Soundline", render(), "Soundline.html", "text/html")
st.caption("Review regions by ear. Save the JSON alongside the original WAV to resume later.")
