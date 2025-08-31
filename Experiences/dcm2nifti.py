import os
import dicom2nifti
import shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

# ====== CONFIG ======
INPUT_ROOT = "/tsi/medical/SSL-Brain/ADNI-Carlo/T1-Only"
OUTPUT_ROOT = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/T1-Nifti"
os.makedirs(OUTPUT_ROOT, exist_ok=True)

MAX_WORKERS = 16  

# ====== CONVERSION FUNCTION ======
def convert_scan(scan_info):
    subject_id, scan_path = scan_info
    image_id = os.path.basename(scan_path)  # Image ID (e.g., 1303066)
    subject_out_dir = os.path.join(OUTPUT_ROOT, subject_id)
    os.makedirs(subject_out_dir, exist_ok=True)

    try:
        dicom2nifti.convert_directory(scan_path, subject_out_dir, compression=True, reorient=True)

        # Rename most recent NIfTI to match Image ID
        nii_files = sorted(Path(subject_out_dir).glob("*.nii.gz"), key=os.path.getmtime)
        if nii_files:
            final_path = os.path.join(subject_out_dir, f"{image_id}.nii.gz")
            shutil.move(str(nii_files[-1]), final_path)
            return f" {subject_id}/{image_id} converted"
        else:
            return f" No output found for {subject_id}/{image_id}"

    except Exception as e:
        return f" Failed {subject_id}/{image_id}: {e}"

# ====== SCAN DISCOVERY ======
def discover_scans():
    scan_list = []
    for subject_id in os.listdir(INPUT_ROOT):
        mprage_dir = os.path.join(INPUT_ROOT, subject_id, "MPRAGE")
        if not os.path.isdir(mprage_dir):
            continue
        for scan_subdir in os.listdir(mprage_dir):
            scan_path = os.path.join(mprage_dir, scan_subdir)
            if os.path.isdir(scan_path):
                # Inside that folder, expect a single subfolder = image ID
                subfolders = [f for f in os.listdir(scan_path) if os.path.isdir(os.path.join(scan_path, f))]
                if subfolders:
                    full_scan_path = os.path.join(scan_path, subfolders[0])
                    scan_list.append((subject_id, full_scan_path))
    return scan_list

# ====== MAIN ======
if __name__ == "__main__":
    scan_infos = discover_scans()
    print(f" Found {len(scan_infos)} scan folders.")

    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        for result in executor.map(convert_scan, scan_infos):
            print(result)

    print(" All conversions completed.")
