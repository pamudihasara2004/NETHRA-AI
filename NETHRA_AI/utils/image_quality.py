import cv2
import numpy as np


def analyze_image_quality(image):
    # Convert PIL image to OpenCV format
    image_array = np.array(image.convert("RGB"))
    image_cv = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)

    # Convert image to grayscale
    gray = cv2.cvtColor(image_cv, cv2.COLOR_BGR2GRAY)

    # 1. Brightness Analysis
    brightness = float(np.mean(gray))

    # 2. Blur Detection
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # 3. Overexposure Detection
    overexposed_pixels = np.sum(gray >= 245)
    total_pixels = gray.size

    overexposure_percentage = (
        overexposed_pixels / total_pixels
    ) * 100

    # 4. Noise Detection
    denoised = cv2.GaussianBlur(gray, (3, 3), 0)

    noise = cv2.absdiff(gray, denoised)
    noise_score = float(np.mean(noise))

    # Quality warnings
    warnings = []

    if brightness < 60:
        warnings.append("low_brightness")

    if brightness > 210:
        warnings.append("high_brightness")

    if blur_score < 50:
        warnings.append("blurry_image")

    if overexposure_percentage > 15:
        warnings.append("overexposed_image")

    if noise_score > 15:
        warnings.append("noisy_image")

    return {
        "brightness": round(brightness, 2),
        "blur_score": round(blur_score, 2),
        "overexposure_percentage": round(
            overexposure_percentage, 2
        ),
        "noise_score": round(noise_score, 2),
        "warnings": warnings
    }