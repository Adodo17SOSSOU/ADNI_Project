import matplotlib.pyplot as plt
import torch
from datasets.simclr_t1_dataset import SimCLR_T1_Dataset3D

def show_slice(volume, title, axis=0):
    vol = volume.squeeze(0).numpy()  # shape: (D, H, W)
    mid = vol.shape[axis] // 2
    if axis == 0:
        slice_2d = vol[mid, :, :]
    elif axis == 1:
        slice_2d = vol[:, mid, :]
    else:
        slice_2d = vol[:, :, mid]
    
    plt.imshow(slice_2d, cmap="gray")
    plt.title(title)
    plt.axis("off")

def main():
    dataset = SimCLR_T1_Dataset3D("/tsi/medical/SSL-Brain/FOMO25-t1-only")
    view1, view2 = dataset[0]  # one sample, two views

    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1)
    show_slice(view1, "Augmentation 1", axis=0)

    plt.subplot(1, 2, 2)
    show_slice(view2, "Augmentation 2", axis=0)

    plt.tight_layout()
    plt.savefig("sample_augmentations.png")
    print("Saved: sample_augmentations.png")


if __name__ == "__main__":
    main()
