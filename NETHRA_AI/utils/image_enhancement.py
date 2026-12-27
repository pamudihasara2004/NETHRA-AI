import cv2
import numpy as np
from PIL import Image


def enhance_image(image, quality_results):
    """
    Automatically enhances an image based on its quality.
    Returns: enhanced PIL image, enhancement status, methods used.
    """

    original = np.array(image.convert("RGB"))
    processed = original.copy()

    brightness = quality_results["brightness"]
    noise_score = quality_results["noise_score"]
    overexposure = quality_results["overexposure_percentage"]

    methods = []

    # Convert to LAB colour space
    lab = cv2.cvtColor(processed, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    # 1. Improve dark images
    if brightness < 60:

        clahe = cv2.createCLAHE(
            clipLimit=2.5,
            tileGridSize=(8, 8)
        )

        l_channel = clahe.apply(l_channel)

        processed = cv2.cvtColor(
            cv2.merge((l_channel, a_channel, b_channel)),
            cv2.COLOR_LAB2RGB
        )

        methods.append("brightness")

    # 2. Handle overexposed images conservatively
    elif brightness > 210 and overexposure > 15:

        gamma = 1.15

        lookup_table = np.array([
            ((i / 255.0) ** gamma) * 255
            for i in range(256)
        ]).astype("uint8")

        processed = cv2.LUT(processed, lookup_table)

        methods.append("exposure")

    # 3. Reduce image noise
    if noise_score > 15:

        processed = cv2.fastNlMeansDenoisingColored(
            processed,
            None,
            7,
            7,
            7,
            21
        )

        methods.append("denoise")

    # 4. Do not artificially sharpen blurry images.
    # Severe blur cannot reliably be recovered.

    enhanced = len(methods) > 0

    enhanced_image = Image.fromarray(processed)

    return enhanced_image, enhanced, methods