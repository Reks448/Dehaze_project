import sys
import cv2
import matplotlib.pyplot as plt
from math_core import recover_image


def dehaze(image_path, omega=0.95):
    img = cv2.imread(image_path)
    if img is None:
        print("Error: Could not load image. Check the file path.")
        return
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = recover_image(img_rgb, "Advanced Baseline (Guided DCP)", omega)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(img_rgb);  axes[0].set_title("Original Hazy Image"); axes[0].axis("off")
    axes[1].imshow(result);   axes[1].set_title("De-hazed Output");     axes[1].axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # usage: python dehaze_baseline.py path/to/hazy.jpg
    dehaze(sys.argv[1] if len(sys.argv) > 1 else "images/hazy_input.jpg")
