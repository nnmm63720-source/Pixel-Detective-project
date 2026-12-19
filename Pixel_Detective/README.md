# Pixel Detective

Interactive Microscopic Image Investigation System.

## Features
- Upload microscope images (PNG, JPG, JPEG, BMP, TIFF).
- Display original and processed images.
- Grayscale, negative, contrast enhancement, Gaussian smoothing,
  median filtering, sharpening, edge detection and threshold segmentation.
- Detect foreground regions with connected components.
- Number regions and show bounding boxes and measurements.
- Inspect RGB and grayscale pixel values at selected coordinates.
- Display image dimensions, brightness, contrast, sharpness estimate,
  grayscale histogram and SHA-256 file fingerprint.
- Download processed images and detected-region data.

## Installation
Use Python 3.10 or newer.

Open a terminal in this folder and run:

    pip install -r requirements.txt

Then run:

    streamlit run app.py

The app normally opens at http://localhost:8501.

## Important
This is an educational image-processing project. The segmentation is based on
thresholding and connected components. It does not confirm cell identity,
detect disease, or provide a medical diagnosis.
