"""
Name: Bhumi Tanwar
Course: Image Processing & Computer Vision
Assignment: Noise Modeling & Image Restoration
Date: 14-Feb-2026
"""

import cv2
import numpy as np
import os
from skimage.metrics import peak_signal_noise_ratio as psnr

# Create outputs folder if it does not exist
if not os.path.exists("outputs"):
    os.makedirs("outputs")


# ---------------------------
# Load Image
# ---------------------------
def load_image(path):
    image = cv2.imread(path)

    if image is None:
        print(f"Error: Could not load image {path}")
        return None

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return gray


# ---------------------------
# Add Gaussian Noise
# ---------------------------
def add_gaussian_noise(image, mean=0, sigma=25):
    gaussian = np.random.normal(mean, sigma, image.shape)
    noisy = image + gaussian
    noisy = np.clip(noisy, 0, 255)
    return noisy.astype(np.uint8)


# ---------------------------
# Add Salt & Pepper Noise
# ---------------------------
def add_salt_pepper_noise(image, prob=0.02):
    noisy = image.copy()

    salt = np.random.rand(*image.shape) < prob
    pepper = np.random.rand(*image.shape) < prob

    noisy[salt] = 255
    noisy[pepper] = 0

    return noisy


# ---------------------------
# Filters
# ---------------------------
def mean_filter(image):
    return cv2.blur(image, (3, 3))


def median_filter(image):
    return cv2.medianBlur(image, 3)


def gaussian_filter(image):
    return cv2.GaussianBlur(image, (3, 3), 0)


# ---------------------------
# MSE Calculation
# ---------------------------
def calculate_mse(original, restored):
    return np.mean((original - restored) ** 2)


# ---------------------------
# Main Processing Function
# ---------------------------
def process_image(image_path, name):

    print(f"\nProcessing {name} image...")

    original = load_image(image_path)
    if original is None:
        return

    # Save original
    cv2.imwrite(f"outputs/{name}_original.jpg", original)

    # Add Noise
    gaussian_noisy = add_gaussian_noise(original)
    sp_noisy = add_salt_pepper_noise(original)

    cv2.imwrite(f"outputs/{name}_gaussian_noise.jpg", gaussian_noisy)
    cv2.imwrite(f"outputs/{name}_sp_noise.jpg", sp_noisy)

    # Apply filters on Gaussian noisy image
    mean_restored = mean_filter(gaussian_noisy)
    median_restored = median_filter(gaussian_noisy)
    gaussian_restored = gaussian_filter(gaussian_noisy)

    cv2.imwrite(f"outputs/{name}_mean.jpg", mean_restored)
    cv2.imwrite(f"outputs/{name}_median.jpg", median_restored)
    cv2.imwrite(f"outputs/{name}_gaussian.jpg", gaussian_restored)

    # Performance Evaluation
    print("Performance Metrics:")

    for label, img in {
        "Mean Filter": mean_restored,
        "Median Filter": median_restored,
        "Gaussian Filter": gaussian_restored
    }.items():

        mse = calculate_mse(original, img)
        psnr_value = psnr(original, img)

        print(f"{label} -> MSE: {mse:.2f}, PSNR: {psnr_value:.2f} dB")


# ---------------------------
# Run for 3 Images
# ---------------------------
if __name__ == "__main__":
    process_image("street.jpg", "street")
    process_image("corridor.jpg", "corridor")
    process_image("parking.jpg", "parking")