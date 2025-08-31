import os
import numpy as np
import nibabel as nib
import SimpleITK as sitk
from glob import glob
from tqdm import tqdm
from skimage.transform import resize

# ==== CONFIG ====
INPUT_ROOT = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/adni-preprocessed"
OUTPUT_ROOT = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/adni-preprocessed-clean"
TARGET_SHAPE = (96, 96, 96)
os.makedirs(OUTPUT_ROOT, exist_ok=True)

# Optional MNI Template for registration (if available)
MNI_TEMPLATE = None  # e.g., "/path/to/MNI152_T1_1mm.nii.gz"

def bias_correction(img_sitk):
    mask = sitk.OtsuThreshold(img_sitk, 0, 1, 200)
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    return corrector.Execute(img_sitk, mask)

def resize_volume(volume, shape=TARGET_SHAPE):
    return resize(volume, shape, order=1, mode='constant', cval=0, anti_aliasing=True)

def zscore(volume):
    mean, std = np.mean(volume), np.std(volume)
    return (volume - mean) / std if std > 0 else volume

def preprocess_npy(npy_path, subject, image_id):
    out_subj = os.path.join(OUTPUT_ROOT, subject)
    os.makedirs(out_subj, exist_ok=True)

    # Load .npy and convert to SimpleITK image
    array = np.load(npy_path)
    while array.ndim > 3:
        array = np.squeeze(array)
    img_sitk = sitk.GetImageFromArray(array.astype(np.float32))

    # Skull stripping: crude method via intensity threshold
    array = sitk.GetArrayFromImage(img_sitk)
    array[array < np.percentile(array, 20)] = 0  # crude "brain mask"
    img_sitk = sitk.GetImageFromArray(array)

    # Bias correction
    img_corrected = bias_correction(img_sitk)

    # Optional: Register to MNI (requires MNI template and more code)
    if MNI_TEMPLATE:
        print(" Registration step not yet implemented (need MNI template).")

    # Convert to NumPy, resize and normalize
    img_np = sitk.GetArrayFromImage(img_corrected)
    img_np = resize_volume(img_np, TARGET_SHAPE)
    img_np = zscore(img_np).astype(np.float32)

    # Save output
    np.save(os.path.join(out_subj, f"{image_id}.npy"), img_np)

# ==== MAIN ====
all_npy_files = glob(os.path.join(INPUT_ROOT, "*", "*.npy"))

for npy_path in tqdm(all_npy_files, desc="Processing scans"):
    subject = os.path.basename(os.path.dirname(npy_path))
    image_id = os.path.splitext(os.path.basename(npy_path))[0]
    try:
        preprocess_npy(npy_path, subject, image_id)
    except Exception as e:
        print(f" Failed {subject}/{image_id}: {e}")

print(f"\n Preprocessing complete. Output saved to: {OUTPUT_ROOT}")
