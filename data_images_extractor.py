import os
import sys
import traceback
import numpy as np
import pandas as pd

from skimage import io, feature
from skimage.color import rgb2gray, rgba2rgb
import cv2
from scipy import ndimage
from PIL import Image

# Optional libraries (for medical formats)
try:
    import nibabel as nib
except Exception:
    nib = None

try:
    import pydicom
except Exception:
    pydicom = None

# --------------------------
# CONFIG - change this path to your dataset folder
# --------------------------
base_folder = r"C:\Users\Will\Downloads\MIRAI\Dataset"
yes_folder = os.path.join(base_folder, "YES")
no_folder = os.path.join(base_folder, "NO")

output_csv = os.path.join(base_folder, "brain_mri_testdata.csv")
failed_log = os.path.join(base_folder, "failed_files.txt")

# --------------------------
# FEATURE CONFIG
# --------------------------
HIST_BINS = 32

feature_names = [
    "mean", "std", "min", "max",
    "contrast", "homogeneity", "energy", "asm",
    "edge_count"
] + [f"hist_{i}" for i in range(HIST_BINS)]

# --------------------------
# Utility: read file (many formats) -> 2D numpy float image in [0,1]
# --------------------------
def read_image_to_2d(path):
    """
    Returns 2D numpy array (float, normalized to 0..1).
    Supports: jpg/png/tif, dcm, nii/nii.gz, hdr/img (Analyze), and other common image formats.
    For 3D volumes (nifti or multi-frame) returns the middle axial slice.
    """
    _, ext = os.path.splitext(path.lower())
    ext = ext.strip()
    ext_gz = path.lower().endswith(".nii.gz")

    # NIFTI (.nii or .nii.gz) and Analyze (.hdr/.img)
    if ext in [".nii"] or ext_gz or ext in [".hdr", ".img"]:
        if nib is None:
            raise RuntimeError("nibabel not installed (pip install nibabel) -> needed for .nii/.hdr/.img")
        imgobj = nib.load(path)
        data = imgobj.get_fdata()
        if data.ndim == 3:
            # take middle slice along z axis
            z = data.shape[2] // 2
            slice2d = data[:, :, z]
        elif data.ndim == 4:
            # choose middle volume then middle slice
            z = data.shape[2] // 2
            slice2d = data[:, :, z, 0]
        else:
            # fallback: collapse to 2D
            slice2d = np.squeeze(data)
        arr = np.array(slice2d, dtype=float)
        # If data likely in original intensity range, scale to 0..1
        if np.nanmax(arr) > 1.0:
            arr = arr - np.nanmin(arr)
            mx = np.nanmax(arr)
            if mx > 0:
                arr = arr / mx
        # ensure 2D
        if arr.ndim != 2:
            arr = np.squeeze(arr)
            if arr.ndim != 2:
                raise ValueError("NIfTI result not 2D after squeezing.")
        return arr.clip(0, 1)

    # DICOM (.dcm)
    if ext == ".dcm":
        if pydicom is None:
            raise RuntimeError("pydicom not installed (pip install pydicom) -> needed for .dcm")
        ds = pydicom.dcmread(path)
        arr = ds.pixel_array.astype(float)
        # If multi-frame, take middle frame
        if arr.ndim == 3:
            z = arr.shape[0] // 2
            arr = arr[z, :, :]
        # normalize
        arr = arr - np.min(arr)
        mx = np.max(arr)
        if mx > 0:
            arr = arr / mx
        return arr.clip(0, 1)

    # Other common image formats (jpg, png, tif, bmp, etc.)
    # Use PIL for robust reading then convert to numpy
    try:
        with Image.open(path) as im:
            im_mode = im.mode  # e.g., "RGBA", "RGB", "L"
            im_arr = np.array(im)
    except Exception:
        # Fallback to skimage io (sometimes handles more exotic files)
        im_arr = io.imread(path)

    # Handle RGBA -> convert to RGB first (drops alpha intelligently)
    if im_arr.ndim == 3 and im_arr.shape[2] == 4:
        # convert to RGB via skimage rgba2rgb (if values in 0..1) else via PIL
        try:
            # If values appear 0..255 -> scale then use rgba2rgb
            if im_arr.dtype == np.uint8 or im_arr.max() > 1.0:
                # convert to float 0..1 for rgba2rgb, then scale back
                float_im = im_arr.astype(float) / 255.0
                float_im = rgba2rgb(float_im)
                im_arr = (float_im * 255.0).astype(np.uint8)
            else:
                im_arr = rgba2rgb(im_arr)
        except Exception:
            # drop alpha channel
            im_arr = im_arr[..., :3]

    # If single-channel with extra dim (H,W,1)
    if im_arr.ndim == 3 and im_arr.shape[2] == 1:
        im_arr = np.squeeze(im_arr, axis=2)

    # If color (3 channels) convert to grayscale
    if im_arr.ndim == 3 and im_arr.shape[2] == 3:
        try:
            gray = rgb2gray(im_arr)
        except Exception:
            # fallback: average channels
            gray = np.mean(im_arr, axis=2)
        im_arr = gray

    # Ensure array is float and normalized 0..1
    arr = im_arr.astype(float)
    if np.nanmax(arr) > 1.0:
        # likely 0..255
        arr = arr - np.nanmin(arr)
        mx = np.nanmax(arr)
        if mx > 0:
            arr = arr / mx
    # If still not 2D, squeeze
    if arr.ndim != 2:
        arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f"Resulting image not 2D. shape={arr.shape}")

    return arr.clip(0, 1)

# --------------------------
# Feature extraction from 2D array
# --------------------------
def extract_features_from_2d(img):
    """
    Input: 2D float image with values roughly in [0,1]
    Output: list of numeric features
    """
    # Basic stats
    mean_val = float(np.nanmean(img))
    std_val = float(np.nanstd(img))
    min_val = float(np.nanmin(img))
    max_val = float(np.nanmax(img))

    # Histogram
    hist, _ = np.histogram(img, bins=HIST_BINS, range=(0.0, 1.0), density=True)
    hist_feats = hist.astype(float).tolist()

    # Resize tiny images to at least something for GLCM (optional)
    h, w = img.shape
    if h < 8 or w < 8:
        img_for_glcm = cv2.resize(img, (max(8, w), max(8, h)), interpolation=cv2.INTER_LINEAR)
    else:
        img_for_glcm = img

    # Convert to uint8 for GLCM
    try:
        g_uint8 = (img_for_glcm * 255).astype('uint8')
        glcm = feature.graycomatrix(g_uint8, distances=[1], angles=[0], symmetric=True, normed=True)
        contrast = float(feature.graycoprops(glcm, 'contrast')[0, 0])
        homogeneity = float(feature.graycoprops(glcm, 'homogeneity')[0, 0])
        energy = float(feature.graycoprops(glcm, 'energy')[0, 0])
        asm = float(feature.graycoprops(glcm, 'ASM')[0, 0])
    except Exception:
        contrast = homogeneity = energy = asm = 0.0

    # Edge count using Canny (safe fallback to zero)
    try:
        edges = cv2.Canny((img * 255).astype('uint8'), 50, 150)
        edge_count = int((edges > 0).sum())
    except Exception:
        edge_count = 0

    feats = [
        mean_val, std_val, min_val, max_val,
        contrast, homogeneity, energy, asm,
        edge_count
    ] + hist_feats

    return feats

# --------------------------
# Main processing loop
# --------------------------
def process_folder(folder, label, data_list, labels_list, failed_list):
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Folder not found: {folder}")
    files = sorted(os.listdir(folder))
    for fname in files:
        path = os.path.join(folder, fname)
        # skip directories
        if os.path.isdir(path):
            continue
        try:
            img2d = read_image_to_2d(path)
            feats = extract_features_from_2d(img2d)
            data_list.append(feats)
            labels_list.append(label)
        except Exception as e:
            tb = traceback.format_exc()
            failed_list.append((path, str(e)))
            print(f"[FAILED] {path}  -> {e}")

def main():
    data = []
    labels = []
    failed = []

    print("Starting processing...\n")
    print("Processing YES folder:", yes_folder)
    process_folder(yes_folder, 1, data, labels, failed)
    print("Processing NO folder:", no_folder)
    process_folder(no_folder, 0, data, labels, failed)

    # Save CSV
    df = pd.DataFrame(data, columns=feature_names)
    df["tumor"] = labels
    df.to_csv(output_csv, index=False)
    print(f"\nSaved CSV: {output_csv}")
    print(f"Total processed rows: {len(data)}")

    # Save failed log
    with open(failed_log, "w", encoding="utf-8") as f:
        if not failed:
            f.write("No failed files.\n")
            print("No failures.")
        else:
            for p, err in failed:
                f.write(f"{p}\t{err}\n")
            print(f"Failed count: {len(failed)}. See log: {failed_log}")

if __name__ == "__main__":
    main()
