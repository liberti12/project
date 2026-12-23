
import os
import sys
from pathlib import Path
from io import BytesIO
import zipfile

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

ROOT = Path(__file__).resolve().parent

sys.path[:] = [
    p for p in sys.path
    if Path(p or os.getcwd()).resolve() != ROOT
]

import streamlit as st
import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

YOLO_PATH = ROOT / "runs" / "segment" / "burrs_continue" / "weights" / "best.pt"
SAM_PATH = ROOT / "sam2.1_hiera_large.pt"
SAM_CONFIG = str(ROOT / "sam2" / "sam2" / "configs" / "sam2.1" / "sam2.1_hiera_l.yaml")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

st.set_page_config(page_title="MetalVision", page_icon="🔩", layout="wide")

st.markdown("""
<style>
.stApp {background:#f3f5f7}
.block-container {max-width:1100px;padding-top:2rem}
.hero {background:#1c2b3a;padding:25px;border-radius:15px;color:white}
.hero h1 {color:white}
div.stButton>button[kind="primary"] {
background:#147d70;color:white;border:0;min-height:48px}
</style>
<div class="hero">
<h1>🔩 MetalVision</h1>
<p>Обнаружение заусенцев на металлических изделиях</p>
</div>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    if not YOLO_PATH.exists():
        raise FileNotFoundError(f"Не найден файл: {YOLO_PATH}")
    if not SAM_PATH.exists():
        raise FileNotFoundError(f"Не найден файл: {SAM_PATH}")

    yolo = YOLO(str(YOLO_PATH))
    sam = build_sam2(
        SAM_CONFIG, str(SAM_PATH), device=DEVICE
    )
    predictor = SAM2ImagePredictor(sam)
    return yolo, predictor


def process_image(pil_image, yolo, predictor, conf):
    rgb = np.array(pil_image.convert("RGB"))

    prediction = yolo.predict(
        source=rgb,
        conf=conf,
        verbose=False,
        device=DEVICE
    )[0]

    if prediction.masks is None or len(prediction.masks.data) == 0:
        return Image.fromarray(rgb), "Заусенцы не обнаружены"

    mask_all = np.zeros(rgb.shape[:2], dtype=np.uint8)

    masks = prediction.masks.data.cpu().numpy()

    for mask in masks:
        resized_mask = cv2.resize(
            mask,
            (rgb.shape[1], rgb.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )
        mask_all[resized_mask > 0.5] = 255

    color_mask = np.zeros_like(rgb)
    color_mask[mask_all > 0] = [255, 0, 0]

    output = cv2.addWeighted(rgb, 0.65, color_mask, 0.35, 0)

    contours, _ = cv2.findContours(
        mask_all, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(output, contours, -1, (255, 0, 0), 2)

    confidence_info = ", ".join(
        f"{score:.2f}" for score in prediction.boxes.conf.cpu().numpy()
    )

    return Image.fromarray(output), (
        f"Обнаружено областей: {len(masks)}. "
        f"Уверенность YOLO: {confidence_info}"
    )
conf = st.slider(
    "Порог уверенности YOLO",
    min_value=0.01,
    max_value=0.95,
    value=0.05,
    step=0.01
)

st.subheader("1. Загрузка фотографий")
uploads = st.file_uploader(
    "Выберите одну или несколько фотографий",
    type=["jpg", "jpeg", "png", "bmp"],
    accept_multiple_files=True
)

if uploads:
    st.write(f"Выбрано фотографий: {len(uploads)}")
    cols = st.columns(min(3, len(uploads)))
    for i, file in enumerate(uploads):
        with cols[i % len(cols)]:
            st.image(
                Image.open(file).convert("RGB"),
                caption=file.name,
                use_container_width=True
            )

if st.button(
    "▶ Начать обработку",
    type="primary",
    use_container_width=True,
    disabled=not uploads
):
    try:
        with st.spinner("Загрузка YOLOv8 и SAM 2.1..."):
            yolo, predictor = load_models()
    except Exception as e:
        st.error("Не удалось загрузить модели.")
        st.exception(e)
        st.stop()

    results = []
    progress = st.progress(0)

    for i, file in enumerate(uploads):
        try:
            original = Image.open(file).convert("RGB")
            with st.spinner(f"Обработка {file.name}..."):
                output, message = process_image(
                    original, yolo, predictor, conf
                )
            results.append((file.name, original, output, message))
        except Exception as e:
            st.error(f"Ошибка {file.name}: {e}")

        progress.progress((i + 1) / len(uploads))

    st.subheader("2. Результаты")

    for i, (name, original, output, message) in enumerate(results):
        st.markdown(f"### {name}")
        left, right = st.columns(2)

        with left:
            st.write("Исходное фото")
            st.image(original, use_container_width=True)

        with right:
            st.write("Обработанное фото")
            st.image(output, use_container_width=True)
            st.caption(message)

            buf = BytesIO()
            output.save(buf, format="PNG")
            st.download_button(
                "Скачать результат",
                data=buf.getvalue(),
                file_name=f"{Path(name).stem}_result.png",
                mime="image/png",
                key=f"download_{i}"
            )

    if len(results) > 1:
        archive = BytesIO()
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for name, _, output, _ in results:
                buf = BytesIO()
                output.save(buf, format="PNG")
                z.writestr(
                    f"{Path(name).stem}_result.png",
                    buf.getvalue()
                )

        st.download_button(
            "Скачать все фотографии ZIP-архивом",
            data=archive.getvalue(),
            file_name="metalvision_results.zip",
            mime="application/zip",
            type="primary"
        )

    st.success(f"Обработано фотографий: {len(results)}")
