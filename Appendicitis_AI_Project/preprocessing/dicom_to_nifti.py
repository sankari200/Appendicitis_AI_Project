import os
import numpy as np
import pydicom
import nibabel as nib


def load_dicom_series(dicom_dir):
    """
    Load DICOM files from a directory and sort them by slice location.
    """
    slices = []

    for file in os.listdir(dicom_dir):
        file_path = os.path.join(dicom_dir, file)
        if file_path.endswith(".dcm"):
            ds = pydicom.dcmread(file_path)
            slices.append(ds)

    # Sort slices by ImagePositionPatient (Z-axis)
    slices.sort(key=lambda x: float(x.ImagePositionPatient[2]))

    return slices


def dicom_to_nifti(dicom_dir, output_path):
    """
    Convert DICOM series to NIfTI format.
    """
    slices = load_dicom_series(dicom_dir)

    if len(slices) == 0:
        raise ValueError("No DICOM files found in directory.")

    # Stack slices into 3D volume
    image_3d = np.stack([s.pixel_array for s in slices], axis=-1)

    # Convert to Hounsfield Units (HU)
    intercept = slices[0].RescaleIntercept
    slope = slices[0].RescaleSlope
    image_3d = image_3d * slope + intercept

    # Get spacing
    pixel_spacing = slices[0].PixelSpacing
    slice_thickness = slices[0].SliceThickness
    spacing = (float(pixel_spacing[0]), float(pixel_spacing[1]), float(slice_thickness))

    # Create affine matrix
    affine = np.diag(spacing + (1.0,))

    # Create NIfTI image
    nifti_img = nib.Nifti1Image(image_3d, affine)

    # Save NIfTI file
    nib.save(nifti_img, output_path)
    print(f"[SUCCESS] Saved NIfTI file at: {output_path}")


if __name__ == "__main__":
    dicom_folder = "../dataset/raw/appendicitis/patient_001/"
    output_nifti = "../dataset/processed/patient_001.nii.gz"

    dicom_to_nifti(dicom_folder, output_nifti)
