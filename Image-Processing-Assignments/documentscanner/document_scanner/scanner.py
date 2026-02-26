"""
SMART DOCUMENT SCANNER & QUALITY ANALYSIS
Sampling + Quantization + OCR Implementation
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import pytesseract

# ================================
# SET YOUR TESSERACT PATH HERE
# (Change if different on your PC)
# ================================
pytesseract.pytesseract.tesseract_cmd = r"C:\Users\STUDENT\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"

print("============================================")
print(" SMART DOCUMENT SCANNER & QUALITY ANALYSIS ")
print("============================================")
print("This system analyzes sampling, quantization and OCR quality.\n")

# Create output folder
os.makedirs("outputs", exist_ok=True)

# ================================
# IMAGE INPUT
# ================================
image_path = input("Enter document image filename (e.g., sample1.jpg): ").strip()

print("\nCurrent Working Directory:", os.getcwd())

image = cv2.imread(image_path)

# Proper error handling
if image is None:
    print("\n❌ ERROR: Image not found!")
    print("Make sure:")
    print("1. Image is inside this folder.")
    print("2. Filename is correct (including .jpg/.png).")
    print("\nFiles available in this folder:")
    print(os.listdir())
    exit()

# Resize to standard size
original = cv2.resize(image, (512, 512))
gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

cv2.imwrite("outputs/original.jpg", original)
cv2.imwrite("outputs/grayscale.jpg", gray)

# ================================
# SAMPLING (Resolution Change)
# ================================
medium = cv2.resize(gray, (256, 256))
medium_up = cv2.resize(medium, (512, 512), interpolation=cv2.INTER_NEAREST)

low = cv2.resize(gray, (128, 128))
low_up = cv2.resize(low, (512, 512), interpolation=cv2.INTER_NEAREST)

cv2.imwrite("outputs/medium_res.jpg", medium_up)
cv2.imwrite("outputs/low_res.jpg", low_up)

# ================================
# QUANTIZATION
# ================================
q8 = gray
q4 = (gray // 16) * 16
q2 = (gray // 64) * 64

cv2.imwrite("outputs/q8.jpg", q8)
cv2.imwrite("outputs/q4.jpg", q4)
cv2.imwrite("outputs/q2.jpg", q2)

# ================================
# OCR PREPROCESSING
# ================================
blur = cv2.GaussianBlur(gray, (5, 5), 0)
_, thresh = cv2.threshold(blur, 150, 255, cv2.THRESH_BINARY)

# ================================
# CLEAN OCR FORMAT FUNCTION
# ================================
def clean_ocr(text):
    lines = text.split("\n")
    clean_lines = [line.strip() for line in lines if line.strip() != ""]
    return "\n".join(clean_lines)

# ================================
# OCR ANALYSIS
# ================================
print("\n=========== OCR ANALYSIS ===========")

versions = {
    "High Resolution (512x512, 8-bit)": thresh,
    "Medium Resolution (256x256)": medium_up,
    "Low Resolution (128x128)": low_up,
    "4-bit Quantized Image": q4,
    "2-bit Quantized Image": q2
}

ocr_report = ""

for title, img in versions.items():
    print("\n--------------------------------------------")
    print("OCR Result:", title)
    print("--------------------------------------------")

    text = pytesseract.image_to_string(img)
    formatted_text = clean_ocr(text)

    if formatted_text == "":
        result = "No readable text detected."
    else:
        result = formatted_text

    print(result)

    ocr_report += "\n\n===== " + title + " =====\n"
    ocr_report += result

# Save OCR results
with open("outputs/ocr_results.txt", "w", encoding="utf-8") as f:
    f.write(ocr_report)

# ================================
# DISPLAY RESULTS
# ================================
plt.figure(figsize=(12, 10))

plt.subplot(3,3,1)
plt.imshow(gray, cmap='gray')
plt.title("Original 512x512")
plt.axis("off")

plt.subplot(3,3,2)
plt.imshow(medium_up, cmap='gray')
plt.title("256x256")
plt.axis("off")

plt.subplot(3,3,3)
plt.imshow(low_up, cmap='gray')
plt.title("128x128")
plt.axis("off")

plt.subplot(3,3,4)
plt.imshow(q8, cmap='gray')
plt.title("8-bit")
plt.axis("off")

plt.subplot(3,3,5)
plt.imshow(q4, cmap='gray')
plt.title("4-bit")
plt.axis("off")

plt.subplot(3,3,6)
plt.imshow(q2, cmap='gray')
plt.title("2-bit")
plt.axis("off")

plt.tight_layout()
plt.savefig("outputs/comparison_figure.png")
plt.show()

# ================================
# OBSERVATIONS
# ================================
print("\n=========== QUALITY OBSERVATION ===========")
print("1. Text clarity decreases with lower resolution.")
print("2. Low resolution significantly reduces OCR accuracy.")
print("3. 4-bit and 2-bit quantization introduce artifacts.")
print("4. High resolution with 8-bit depth gives best OCR results.")
print("5. Sampling and quantization directly affect readability.")

print("\nAll results saved inside 'outputs' folder.")