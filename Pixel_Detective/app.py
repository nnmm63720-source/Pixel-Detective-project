import hashlib
import io

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image


# ============================================================
# PIXEL DETECTIVE
# Interactive Microscopic Image Investigation System
# ============================================================

st.set_page_config(
    page_title="Pixel Detective",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------- Styling ---------------------------

st.markdown(
    """
    <style>
    .stApp {
        background: #071716;
        color: #edf7f5;
    }
    [data-testid="stSidebar"] {
        background: #0c2421;
    }
    h1, h2, h3 {
        color: #e9fffb !important;
    }
    [data-testid="stMetric"] {
        background: #102b27;
        border: 1px solid #24534c;
        padding: 12px;
        border-radius: 14px;
    }
    div[data-testid="stAlert"] {
        border-radius: 12px;
    }
    .section-note {
        color: #a9c8c1;
        font-size: 0.92rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🔬 Pixel Detective")
st.subheader("Interactive Microscopic Image Investigation System")
st.write(
    "Explore microscopic images, detect visible regions, inspect pixel values, "
    "and compare image-processing results."
)
st.caption(
    "Educational image-processing software. It does not diagnose diseases "
    "or replace laboratory examination."
)


# ------------------------- Helpers ---------------------------

def decode_uploaded_image(uploaded_file):
    """Decode an uploaded image safely with OpenCV."""
    file_bytes = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("The selected file is not a supported or readable image.")
    return image_bgr, file_bytes


def bgr_to_rgb(image):
    """Convert BGR image to RGB for Streamlit display."""
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def to_display_image(image):
    """Return a display-compatible RGB or grayscale image."""
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
    return bgr_to_rgb(image)


def make_download_png(image):
    """Encode a grayscale or BGR image as PNG bytes."""
    if image.ndim == 2:
        success, encoded = cv2.imencode(".png", image)
    else:
        success, encoded = cv2.imencode(".png", image)
    if not success:
        raise ValueError("Could not encode the processed image.")
    return encoded.tobytes()


def calculate_quality_metrics(gray_image):
    """Calculate simple descriptive image-quality measurements."""
    brightness = float(np.mean(gray_image))
    contrast = float(np.std(gray_image))
    sharpness = float(cv2.Laplacian(gray_image, cv2.CV_64F).var())
    return brightness, contrast, sharpness


def apply_processing(image_bgr, operation, threshold_value):
    """Apply the selected processing operation."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    if operation == "Original image":
        return image_bgr.copy()

    if operation == "Grayscale":
        return gray

    if operation == "Negative":
        return 255 - image_bgr

    if operation == "Contrast enhancement":
        return cv2.equalizeHist(gray)

    if operation == "Gaussian smoothing":
        return cv2.GaussianBlur(image_bgr, (5, 5), 0)

    if operation == "Median filtering":
        return cv2.medianBlur(image_bgr, 5)

    if operation == "Sharpening":
        kernel = np.array(
            [[0, -1, 0],
             [-1, 5, -1],
             [0, -1, 0]],
            dtype=np.float32,
        )
        return cv2.filter2D(image_bgr, -1, kernel)

    if operation == "Edge detection":
        return cv2.Canny(gray, 60, 150)

    if operation == "Threshold segmentation":
        _, binary = cv2.threshold(
            gray,
            int(threshold_value),
            255,
            cv2.THRESH_BINARY,
        )
        return binary

    return image_bgr.copy()


def detect_regions(binary_image, min_area):
    """
    Detect connected foreground regions in a binary image.
    Returns a numbered overlay and a DataFrame of region properties.
    """
    number_of_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary_image, connectivity=8
    )

    overlay = cv2.cvtColor(binary_image, cv2.COLOR_GRAY2BGR)
    rows = []
    displayed_id = 0

    for label_id in range(1, number_of_labels):
        x, y, width, height, area = stats[label_id]

        if int(area) < int(min_area):
            continue

        displayed_id += 1
        center_x, center_y = centroids[label_id]

        cv2.rectangle(
            overlay,
            (int(x), int(y)),
            (int(x + width - 1), int(y + height - 1)),
            (70, 230, 190),
            2,
        )
        cv2.putText(
            overlay,
            str(displayed_id),
            (int(x), max(18, int(y) - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 220, 255),
            2,
            cv2.LINE_AA,
        )

        rows.append(
            {
                "Object ID": displayed_id,
                "Area (pixels)": int(area),
                "Width (pixels)": int(width),
                "Height (pixels)": int(height),
                "Center X": round(float(center_x), 2),
                "Center Y": round(float(center_y), 2),
            }
        )

    return overlay, pd.DataFrame(rows)


# ---------------------- Image upload -------------------------

uploaded_file = st.file_uploader(
    "Upload a microscope image",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
    help="Supported formats: PNG, JPG, JPEG, BMP and TIFF.",
)

if uploaded_file is None:
    st.info("Upload a microscopy image to start your investigation.")
    st.markdown(
        """
        ### What can Pixel Detective do?
        - Display the original and processed image.
        - Apply common image-processing operations.
        - Detect foreground regions and show numbered bounding boxes.
        - Inspect RGB and grayscale values at a selected pixel.
        - Calculate basic image measurements and display a histogram.
        - Download the processed image.
        """
    )
    st.stop()

try:
    image_bgr, uploaded_bytes = decode_uploaded_image(uploaded_file)
except ValueError as error:
    st.error(str(error))
    st.stop()

height, width = image_bgr.shape[:2]
gray_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
fingerprint = hashlib.sha256(uploaded_bytes.tobytes()).hexdigest()

# --------------------- Sidebar controls ----------------------

with st.sidebar:
    st.header("⚙️ Investigation Settings")

    operation = st.selectbox(
        "Choose an image operation",
        [
            "Original image",
            "Grayscale",
            "Negative",
            "Contrast enhancement",
            "Gaussian smoothing",
            "Median filtering",
            "Sharpening",
            "Edge detection",
            "Threshold segmentation",
        ],
    )

    threshold_value = st.slider(
        "Threshold value",
        min_value=0,
        max_value=255,
        value=120,
        help="Used for threshold segmentation and region detection.",
    )

    minimum_area = st.slider(
        "Minimum detected region area",
        min_value=1,
        max_value=5000,
        value=80,
        step=1,
        help="Smaller regions are ignored in the object-detection demonstration.",
    )

    invert_mask = st.checkbox(
        "Invert foreground/background in Object Detective",
        value=False,
    )

processed_image = apply_processing(
    image_bgr,
    operation,
    threshold_value,
)

# ------------------------- Main tabs -------------------------

tab_explorer, tab_detective, tab_pixels, tab_fingerprint = st.tabs(
    [
        "🧭 Image Explorer",
        "🧩 Object Detective",
        "🔎 Pixel Investigation",
        "🧬 Digital Fingerprint",
    ]
)


# ----------------------- Image Explorer ----------------------

with tab_explorer:
    st.header("Original and Processed Image")
    st.write(
        "Select an operation from the sidebar. The processed image updates "
        "according to the selected operation."
    )

    original_column, processed_column = st.columns(2)

    with original_column:
        st.image(
            bgr_to_rgb(image_bgr),
            caption="Original image",
            use_container_width=True,
        )

    with processed_column:
        st.image(
            to_display_image(processed_image),
            caption=operation,
            use_container_width=True,
        )

    st.download_button(
        label="⬇️ Download processed image",
        data=make_download_png(processed_image),
        file_name="pixel_detective_processed.png",
        mime="image/png",
    )

    st.divider()
    st.subheader("Image details")
    detail_1, detail_2, detail_3 = st.columns(3)
    detail_1.metric("Width", f"{width} pixels")
    detail_2.metric("Height", f"{height} pixels")
    detail_3.metric("Total pixels", f"{width * height:,}")


# ----------------------- Object Detective --------------------

with tab_detective:
    st.header("Object Detective")
    st.write(
        "This section uses thresholding and connected-component analysis "
        "to find foreground regions. It is a basic segmentation demonstration."
    )

    _, binary_mask = cv2.threshold(
        gray_image,
        int(threshold_value),
        255,
        cv2.THRESH_BINARY,
    )

    if invert_mask:
        binary_mask = 255 - binary_mask

    morphology_kernel = np.ones((3, 3), dtype=np.uint8)
    cleaned_mask = cv2.morphologyEx(
        binary_mask,
        cv2.MORPH_OPEN,
        morphology_kernel,
    )

    numbered_overlay, regions_table = detect_regions(
        cleaned_mask,
        minimum_area,
    )

    mask_column, overlay_column = st.columns(2)

    with mask_column:
        st.image(
            binary_mask,
            caption="Threshold mask",
            use_container_width=True,
        )

    with overlay_column:
        st.image(
            bgr_to_rgb(numbered_overlay),
            caption="Detected regions with bounding boxes",
            use_container_width=True,
        )

    st.metric("Detected regions", int(len(regions_table)))

    if regions_table.empty:
        st.warning(
            "No regions passed the current settings. Try changing the "
            "threshold value, inversion option, or minimum area."
        )
    else:
        st.subheader("Detected region information")
        st.dataframe(
            regions_table,
            use_container_width=True,
            hide_index=True,
        )

        selected_object = st.selectbox(
            "Choose a region to inspect",
            regions_table["Object ID"].tolist(),
        )

        selected_row = regions_table[
            regions_table["Object ID"] == selected_object
        ].iloc[0]

        st.write(
            f"**Region {selected_object}** — "
            f"area: {selected_row['Area (pixels)']} pixels; "
            f"bounding box: {selected_row['Width (pixels)']} × "
            f"{selected_row['Height (pixels)']} pixels; "
            f"center: ({selected_row['Center X']}, "
            f"{selected_row['Center Y']})."
        )

        csv_data = regions_table.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download detected-region data (CSV)",
            data=csv_data,
            file_name="detected_regions.csv",
            mime="text/csv",
        )


# ---------------------- Pixel Investigation ------------------

with tab_pixels:
    st.header("Pixel Investigation")
    st.write(
        "Choose an X and Y coordinate to inspect the pixel at that location."
    )

    x_column, y_column = st.columns(2)

    with x_column:
        x_coordinate = st.number_input(
            "X coordinate",
            min_value=0,
            max_value=width - 1,
            value=width // 2,
            step=1,
        )

    with y_column:
        y_coordinate = st.number_input(
            "Y coordinate",
            min_value=0,
            max_value=height - 1,
            value=height // 2,
            step=1,
        )

    x_coordinate = int(x_coordinate)
    y_coordinate = int(y_coordinate)

    pixel_bgr = image_bgr[y_coordinate, x_coordinate]
    pixel_rgb = pixel_bgr[::-1]
    gray_value = int(gray_image[y_coordinate, x_coordinate])

    st.markdown(
        f"**Selected coordinate:** X = {x_coordinate}, Y = {y_coordinate}"
    )

    red_col, green_col, blue_col, gray_col = st.columns(4)
    red_col.metric("Red", int(pixel_rgb[0]))
    green_col.metric("Green", int(pixel_rgb[1]))
    blue_col.metric("Blue", int(pixel_rgb[2]))
    gray_col.metric("Grayscale", gray_value)

    marked_image = image_bgr.copy()
    cv2.drawMarker(
        marked_image,
        (x_coordinate, y_coordinate),
        (0, 255, 255),
        markerType=cv2.MARKER_CROSS,
        markerSize=20,
        thickness=2,
    )

    st.image(
        bgr_to_rgb(marked_image),
        caption="Selected pixel location",
        use_container_width=True,
    )


# ---------------------- Digital Fingerprint ------------------

with tab_fingerprint:
    st.header("Digital Image Fingerprint")
    st.write(
        "A compact description of the uploaded image, including dimensions, "
        "basic intensity measurements, a histogram, and a file hash."
    )

    brightness, contrast, sharpness = calculate_quality_metrics(gray_image)

    width_metric, height_metric, channel_metric = st.columns(3)
    width_metric.metric("Image width", f"{width} px")
    height_metric.metric("Image height", f"{height} px")
    channel_metric.metric("Colour channels", "3")

    brightness_metric, contrast_metric, sharpness_metric = st.columns(3)
    brightness_metric.metric("Mean brightness", f"{brightness:.2f}")
    contrast_metric.metric("Contrast (standard deviation)", f"{contrast:.2f}")
    sharpness_metric.metric("Sharpness estimate", f"{sharpness:.2f}")

    st.subheader("Grayscale intensity histogram")
    figure, axis = plt.subplots(figsize=(9, 3.5))
    axis.hist(
        gray_image.ravel(),
        bins=256,
        range=(0, 256),
        color="#159e91",
    )
    axis.set_xlabel("Pixel intensity")
    axis.set_ylabel("Number of pixels")
    axis.set_title("Distribution of grayscale pixel intensities")
    axis.grid(alpha=0.2)
    st.pyplot(figure)
    plt.close(figure)

    st.subheader("File fingerprint")
    st.code(f"SHA-256: {fingerprint}")

    st.caption(
        "Brightness, contrast and sharpness are simple numerical descriptions. "
        "They are not clinical quality scores."
    )


# --------------------------- Footer ---------------------------

st.divider()
st.caption(
    "Pixel Detective | Educational microscopic image-processing project. "
    "Detected regions are computational regions, not confirmed cells. "
    "The program does not diagnose diseases."
)
