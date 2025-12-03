# app.py
"""
Streamlit Image Tools — resilient to missing cv2
Save as app.py (no spaces). If opencv-python-headless is installed, object detection uses cv2.
Otherwise the app uses Pillow-only alternatives and disables contour detection.

Requirements file should include at least:
  streamlit
  pillow
  numpy
(plus opencv-python-headless if you want contour detection)
"""

import streamlit as st
from PIL import Image, ImageOps
import numpy as np
import io
import zipfile
from typing import List, Tuple, Optional

# Try import cv2, but don't fail if missing
try:
    import cv2  # type: ignore
    HAS_CV2 = True
except Exception:
    cv2 = None  # type: ignore
    HAS_CV2 = False

st.set_page_config(page_title="Image Tools (robust)", layout="wide")

# -----------------------
# Helpers
# -----------------------
def pil_to_cv2(pil_img: Image.Image) -> np.ndarray:
    arr = np.array(pil_img)
    if arr.ndim == 2:
        return arr
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if HAS_CV2 else arr[..., ::-1]  # fallback

def cv2_to_pil(cv2_img: np.ndarray) -> Image.Image:
    if cv2_img.ndim == 2:
        return Image.fromarray(cv2_img)
    if HAS_CV2:
        rgb = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)
    else:
        # assume arr is RGB already
        return Image.fromarray(cv2_img[..., ::-1])

def pil_bytes(pil_img: Image.Image, fmt="PNG") -> bytes:
    b = io.BytesIO()
    pil_img.save(b, format=fmt)
    return b.getvalue()

# -----------------------
# Pillow fallbacks for transforms
# -----------------------
def pil_grayscale(img: Image.Image) -> Image.Image:
    return img.convert("L")

def pil_rotate(img: Image.Image, angle: int) -> Image.Image:
    # Pillow rotate uses counter-clockwise degrees; expand=True avoids cropping
    return img.rotate(angle, expand=True)

def pil_mirror(img: Image.Image) -> Image.Image:
    return ImageOps.mirror(img)

def pil_slice_vertical(img: Image.Image, start_px: int, end_px: int) -> Image.Image:
    w, h = img.size
    return img.crop((start_px, 0, end_px, h))

def pil_slice_horizontal(img: Image.Image, start_px: int, end_px: int) -> Image.Image:
    w, h = img.size
    return img.crop((0, start_px, w, end_px))

def pil_make_grid(img: Image.Image, rows: int, cols: int) -> Tuple[List[Image.Image], Image.Image]:
    w, h = img.size
    block_w = w // cols
    block_h = h // rows
    blocks = []
    # create annotated image (draw grid lines)
    annotated = img.convert("RGB")
    from PIL import ImageDraw
    draw = ImageDraw.Draw(annotated)
    for r in range(rows):
        for c in range(cols):
            x1 = c * block_w
            y1 = r * block_h
            x2 = (c + 1) * block_w if c < cols - 1 else w
            y2 = (r + 1) * block_h if r < rows - 1 else h
            blocks.append(img.crop((x1, y1, x2, y2)))
            draw.rectangle([x1, y1, x2 - 1, y2 - 1], outline=(255, 0, 0))
    return blocks, annotated

# -----------------------
# cv2 object detection (only if cv2 present)
# -----------------------
def cv2_detect_contours(bgr_img: np.ndarray, blur_ksize=7, min_area=200):
    """
    Return: annotated_bgr, boxes_list, threshold_image (grayscale)
    """
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    if blur_ksize % 2 == 0:
        blur_ksize += 1
    blurred = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)
    _, th = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    annotated = bgr_img.copy()
    boxes = []
    for cnt in contours:
        a = cv2.contourArea(cnt)
        if a < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        boxes.append((x, y, w, h))
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
    return annotated, boxes, th

# -----------------------
# UI
# -----------------------
st.title("🖼️ Image Tools — resilient (Pillow-first, optional cv2)")
if not HAS_CV2:
    st.info("Note: OpenCV (cv2) not found. App will still work using Pillow. Contour-based detection & some cv2-specific fast ops are disabled until you add 'opencv-python-headless' to requirements.txt.")

with st.sidebar:
    st.header("Upload")
    uploaded = st.file_uploader("Upload image (png/jpg/...)", type=["png", "jpg", "jpeg", "bmp", "tiff"])
    st.markdown("---")
    st.header("Transforms")
    show_original = st.checkbox("Show original", True)
    show_shape = st.checkbox("Show shape", True)
    do_gray = st.checkbox("Convert to grayscale", False)
    st.markdown("---")
    st.subheader("Rotate / Mirror")
    rotate_choice = st.selectbox("Rotate", ["None", "90", "180", "270", "Arbitrary"], index=0)
    angle = 0
    if rotate_choice == "Arbitrary":
        angle = st.slider("Angle (deg)", 0, 359, 15)
    else:
        if rotate_choice != "None":
            angle = int(rotate_choice)
    mirror = st.checkbox("Mirror (horizontal)", False)
    st.markdown("---")
    st.subheader("Slicing")
    do_slicing = st.checkbox("Enable slicing examples", True)
    v_start = st.slider("Vertical start %", 0, 100, 0)
    v_end = st.slider("Vertical end %", 0, 100, 100)
    h_start = st.slider("Horizontal start %", 0, 100, 0)
    h_end = st.slider("Horizontal end %", 0, 100, 100)
    st.markdown("---")
    st.subheader("Grid")
    do_grid = st.checkbox("Make grid", True)
    grid_rows = st.number_input("Rows", 1, 20, 3)
    grid_cols = st.number_input("Cols", 1, 20, 4)
    st.markdown("---")
    st.subheader("Object detection (cv2 only)")
    do_detect = st.checkbox("Run threshold+contour detection", value=False)
    blur_k = st.slider("Blur kernel (odd)", 1, 31, 7, step=2)
    min_area = st.number_input("Min area (px)", min_value=1, max_value=10_000_000, value=200)
    st.markdown("---")
    st.header("Output")
    fmt = st.selectbox("Download format", ["PNG", "JPEG"], index=0)

if uploaded is None:
    st.info("Upload an image to begin.")
    st.stop()

# Open with Pillow
try:
    pil = Image.open(uploaded).convert("RGB")
except Exception as e:
    st.error(f"Couldn't open image: {e}")
    st.stop()

w, h = pil.size

col1, col2 = st.columns([1, 2])
with col1:
    if show_original:
        st.subheader("Original")
        st.image(pil, use_column_width=True)
    if show_shape:
        st.write(f"Width: {w}px • Height: {h}px • Mode: {pil.mode}")

# Apply pipeline (Pillow-first)
proc = pil.copy()

if do_gray:
    proc = pil_grayscale(proc)

if angle:
    proc = pil_rotate(proc, angle)

if mirror:
    proc = pil_mirror(proc)

with col2:
    st.subheader("Processed")
    st.image(proc, use_column_width=True)

# Downloads
st.markdown("### Downloads")
c1, c2 = st.columns(2)
with c1:
    st.write("Original")
    st.download_button("Download original", data=pil_bytes(pil, fmt), file_name=f"original.{fmt.lower()}", mime=f"image/{fmt.lower()}")
with c2:
    st.write("Processed")
    st.download_button("Download processed", data=pil_bytes(proc, fmt), file_name=f"processed.{fmt.lower()}", mime=f"image/{fmt.lower()}")

# Slicing
if do_slicing:
    st.subheader("Slicing")
    v_s = int(w * (v_start / 100.0))
    v_e = int(w * (v_end / 100.0))
    h_s = int(h * (h_start / 100.0))
    h_e = int(h * (h_end / 100.0))

    if v_s >= v_e:
        st.warning("Vertical start >= end — adjust sliders.")
    else:
        v_slice = pil_slice_vertical(pil, v_s, v_e)
        st.write(f"Vertical slice: x=[{v_s},{v_e}] px")
        st.image(v_slice, width=300)
        st.download_button("Download vertical slice", data=pil_bytes(v_slice, fmt), file_name=f"vertical_slice.{fmt.lower()}", mime=f"image/{fmt.lower()}")

    if h_s >= h_e:
        st.warning("Horizontal start >= end — adjust sliders.")
    else:
        h_slice = pil_slice_horizontal(pil, h_s, h_e)
        st.write(f"Horizontal slice: y=[{h_s},{h_e}] px")
        st.image(h_slice, width=300)
        st.download_button("Download horizontal slice", data=pil_bytes(h_slice, fmt), file_name=f"horizontal_slice.{fmt.lower()}", mime=f"image/{fmt.lower()}")

# Grid
if do_grid:
    st.subheader(f"Grid {grid_rows} × {grid_cols}")
    blocks, annotated = pil_make_grid(pil, grid_rows, grid_cols)
    st.image(annotated, caption="Annotated grid", use_column_width=True)
    st.download_button("Download annotated grid", data=pil_bytes(annotated, fmt), file_name=f"grid_{grid_rows}x{grid_cols}.{fmt.lower()}", mime="image/{fmt.lower()}")

    st.write("Blocks")
    cols = st.columns(min(6, grid_cols))
    for idx, block in enumerate(blocks, start=1):
        c = cols[(idx - 1) % len(cols)]
        with c:
            c.image(block, caption=f"Block {idx}")
            c.download_button("DL", data=pil_bytes(block, fmt), file_name=f"grid_block_{idx}.{fmt.lower()}", mime=f"image/{fmt.lower()}")

    # zip download
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        for idx, block in enumerate(blocks, start=1):
            zf.writestr(f"grid_block_{idx}.{fmt.lower()}", pil_bytes(block, fmt))
    st.download_button("Download all blocks (zip)", data=zbuf.getvalue(), file_name=f"grid_blocks_{grid_rows}x{grid_cols}.zip", mime="application/zip")

# Object detection (cv2 only)
if do_detect:
    if not HAS_CV2:
        st.warning("OpenCV not available. Install 'opencv-python-headless' in requirements.txt to enable detection.")
    else:
        # convert PIL to BGR numpy
        bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        annotated_bgr, boxes, th = cv2_detect_contours(bgr, blur_ksize=blur_k, min_area=int(min_area))
        st.subheader("Detection")
        st.write(f"Found {len(boxes)} objects (min area {min_area}).")
        st.image(Image.fromarray(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)), use_column_width=True)
        st.download_button("Download annotated detection", data=pil_bytes(Image.fromarray(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)), fmt), file_name=f"detection.{fmt.lower()}", mime=f"image/{fmt.lower()}")
        # show threshold
        st.write("Threshold image")
        st.image(Image.fromarray(th), width=400)
        st.download_button("Download threshold", data=pil_bytes(Image.fromarray(th.convert("L") if isinstance(th, Image.Image) else Image.fromarray(th)), fmt), file_name=f"threshold.{fmt.lower()}", mime=f"image/{fmt.lower()}")

st.caption("Built with Pillow. Optional OpenCV (cv2) features enabled if 'opencv-python-headless' is installed.")
