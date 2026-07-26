"""TrafficSight — Streamlit GUI.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import csv
import io
from pathlib import Path

import cv2
import streamlit as st

from src.detector import VehicleAndPersonDetector
from src.io_utils import load_image_from_bytes, load_image_from_path
from src.pipeline import PipelineResult, run_pipeline

SAMPLE_DIR = Path(__file__).parent / "sample_images"

st.set_page_config(page_title="TrafficSight", page_icon="🚦", layout="wide")


@st.cache_resource(show_spinner="Loading detection model (first run only)...")
def load_detector(conf: float) -> VehicleAndPersonDetector:
    return VehicleAndPersonDetector(conf=conf)


def encode_png(image_bgr) -> bytes:
    ok, buf = cv2.imencode(".png", image_bgr)
    return buf.tobytes() if ok else b""


def result_to_csv_row(name: str, result: PipelineResult) -> list[str]:
    colours = ";".join(f"{k}={v}" for k, v in sorted(result.colour_breakdown.items()))
    return [name, str(result.total_cars), str(result.total_people), colours]


def main() -> None:
    st.title("🚦 TrafficSight")
    st.caption("Detects cars & people, classifies each car's colour, and counts both.")

    with st.sidebar:
        st.header("Controls")
        conf = st.slider("Detection confidence", 0.10, 0.90, 0.35, 0.05)
        uploaded_files = st.file_uploader(
            "Upload traffic image(s)",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
        )

        sample_files = sorted(SAMPLE_DIR.glob("*.jpg")) if SAMPLE_DIR.exists() else []
        sample_names = ["(none)"] + [p.name for p in sample_files]
        sample_choice = st.selectbox("...or use a bundled sample image", sample_names)

        run_clicked = st.button("Run detection", type="primary")

        st.markdown("---")
        st.caption(
            "Box colour rule: **blue** cars → 🟥 red box · every other colour → 🟦 blue box. "
            "Detected people are boxed in green."
        )

    # Gather (name, raw_bytes_or_path) pairs without decoding yet, so a bad
    # file can be reported per-image instead of crashing the whole run.
    pending: list[tuple[str, bytes | str]] = []
    if uploaded_files:
        for f in uploaded_files:
            pending.append((f.name, f.getvalue()))
    elif sample_choice != "(none)":
        pending.append((sample_choice, str(SAMPLE_DIR / sample_choice)))

    if not run_clicked:
        st.info(
            "Upload one or more images, or pick a bundled sample, "
            "then click **Run detection**."
        )
        return

    if not pending:
        st.warning("Please upload an image or choose a sample first.")
        return

    detector = load_detector(conf)
    csv_rows = [["image", "total_cars", "total_people", "colour_breakdown"]]

    for name, source in pending:
        st.divider()
        st.subheader(name)

        image = (
            load_image_from_bytes(source) if isinstance(source, bytes)
            else load_image_from_path(source)
        )

        if image is None:
            st.error(f"Couldn't read **{name}** — is it a valid, uncorrupted image file?")
            continue

        col_in, col_out = st.columns(2)
        with col_in:
            st.markdown("**Input**")
            st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_container_width=True)

        with st.spinner("Running detection..."):
            result = run_pipeline(image, detector)

        with col_out:
            st.markdown("**Annotated**")
            st.image(
                cv2.cvtColor(result.annotated_image, cv2.COLOR_BGR2RGB),
                use_container_width=True,
            )

        m1, m2, m3 = st.columns(3)
        m1.metric("Total Cars", result.total_cars)
        m2.metric("People", result.total_people)
        breakdown = ", ".join(f"{k}: {v}" for k, v in sorted(result.colour_breakdown.items()))
        m3.metric("Colour breakdown", breakdown or "—")

        st.download_button(
            "Download annotated image",
            data=encode_png(result.annotated_image),
            file_name=f"annotated_{Path(name).stem}.png",
            mime="image/png",
            key=f"dl_{name}",
        )

        csv_rows.append(result_to_csv_row(name, result))

    if len(csv_rows) > 1:
        buf = io.StringIO()
        csv.writer(buf).writerows(csv_rows)
        st.divider()
        st.download_button(
            "Download detections log (CSV)",
            data=buf.getvalue(),
            file_name="detections_log.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
