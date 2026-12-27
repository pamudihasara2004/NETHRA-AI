
import streamlit as st
import numpy as np
import json
import io

from PIL import Image, ImageOps, ImageDraw, ImageFont
from ultralytics import YOLO
from collections import Counter
from pathlib import Path

from utils.image_duplicates import check_duplicate, register_image
from utils.image_quality import analyze_image_quality
from utils.image_enhancement import enhance_image


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="NETHRA AI",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent
FONT_FOLDER = BASE_DIR / "assets" / "fonts"


# ==================================================
# OBJECT TRANSLATIONS
# ==================================================

OBJECT_TRANSLATIONS = {
    "person": {"සිංහල": "පුද්ගලයා", "தமிழ்": "நபர்"},
    "chair": {"සිංහල": "පුටුව", "தமிழ்": "நாற்காலி"},
    "bottle": {"සිංහල": "බෝතලය", "தமிழ்": "பாட்டில்"},
    "cup": {"සිංහල": "කෝප්පය", "தமிழ்": "கோப்பை"},
    "book": {"සිංහල": "පොත", "தமிழ்": "புத்தகம்"},
    "laptop": {"සිංහල": "ලැප්ටොප් පරිගණකය", "தமிழ்": "மடிக்கணினி"},
    "cell phone": {"සිංහල": "ජංගම දුරකථනය", "தமிழ்": "கைபேசி"},
    "dining table": {"සිංහල": "මේසය", "தமிழ்": "சாப்பாட்டு மேசை"},
    "car": {"සිංහල": "මෝටර් රථය", "தமிழ்": "கார்"},
    "bus": {"සිංහල": "බස් රථය", "தமிழ்": "பேருந்து"},
    "motorcycle": {"සිංහල": "යතුරුපැදිය", "தமிழ்": "மோட்டார் சைக்கிள்"},
    "bicycle": {"සිංහල": "බයිසිකලය", "தமிழ்": "மிதிவண்டி"},
    "dog": {"සිංහල": "බල්ලා", "தமிழ்": "நாய்"},
    "cat": {"සිංහල": "පූසා", "தமிழ்": "பூனை"},
    "bird": {"සිංහල": "කුරුල්ලා", "தமிழ்": "பறவை"},
    "umbrella": {"සිංහල": "කුඩය", "தமிழ்": "குடை"},
    "banana": {"සිංහල": "කෙසෙල් ගෙඩිය", "தமிழ்": "வாழைப்பழம்"}
}


def translate_object(object_name, language):

    fallback = (
        "හඳුනා නොගත් වස්තුව"
        if language == "සිංහල"
        else "அடையாளம் தெரியாத பொருள்"
    )

    translations = OBJECT_TRANSLATIONS.get(object_name.lower())

    if translations is None:
        return fallback

    return translations.get(language, fallback)


# ==================================================
# LANGUAGE TEXT
# ==================================================

TEXT = {
    "සිංහල": {
        "subtitle": "බුද්ධිමත් වස්තු හඳුනාගැනීමේ පද්ධතිය",
        "language": "භාෂාව තෝරන්න",
        "upload": "රූපයක් උඩුගත කරන්න",
        "camera": "කැමරාව භාවිත කරන්න",
        "upload_help": "JPG, JPEG, PNG හෝ WEBP රූපයක් තෝරන්න",
        "camera_help": "කැමරාවෙන් රූපයක් ලබාගන්න",
        "take_photo": "ඡායාරූපය ගන්න",
        "clear_photo": "ඡායාරූපය ඉවත් කරන්න",
        "upload_button": "රූපය තෝරන්න",
        "analyze": "රූපය විශ්ලේෂණය කරන්න",
        "preview": "තෝරාගත් රූපය",
        "processing": "රූපය විශ්ලේෂණය කරමින් පවතී...",
        "total": "මුළු වස්තු ගණන",
        "types": "වස්තු වර්ග ගණන",
        "counts": "එක් එක් වස්තු වර්ගයේ ගණන",
        "results": "හඳුනාගත් වස්තු",
        "output": "හඳුනාගත් රූපය",
        "confidence": "විශ්වාසනීයතා මට්ටම",
        "no_objects": "මෙම රූපයේ වස්තු හඳුනාගත නොහැකි විය.",
        "upload_first": "කරුණාකර පළමුව රූපයක් තෝරන්න.",
        "error": "රූපය විශ්ලේෂණය කිරීමේදී දෝෂයක් ඇති විය.",
        "small_image": "රූපයේ ප්‍රමාණය ඉතා කුඩාය.",
        "failed_image": "රූපය විවෘත කළ නොහැක.",
        "duplicate_title": "රූපයේ සමානතාව පරීක්ෂාව",
        "exact_duplicate": "මෙම රූපය මීට පෙර උඩුගත කර ඇත.",
        "near_duplicate": "මෙම රූපය පෙර උඩුගත කළ රූපයකට සමාන වේ.",
        "new_image": "මෙය නව රූපයකි.",
        "quality_title": "රූපයේ ගුණාත්මකභාවය",
        "brightness": "දීප්තිය",
        "blur": "පැහැදිලිභාවය",
        "overexposure": "අධික ආලෝකය",
        "noise": "රූපයේ ශබ්ද මට්ටම",
        "quality_warnings": "ගුණාත්මකභාවය පිළිබඳ අනතුරු ඇඟවීම්",
        "low_brightness": "රූපය අඳුරු විය හැකිය.",
        "high_brightness": "රූපය ඉතා දීප්තිමත් විය හැකිය.",
        "blurry_image": "රූපය බොඳ වී තිබිය හැකිය. වඩාත් පැහැදිලි රූපයක් ලබාගන්න.",
        "overexposed_image": "රූපයේ ඇතැම් ප්‍රදේශවල අධික ආලෝකයක් ඇත.",
        "noisy_image": "රූපයේ අනවශ්‍ය ශබ්ද මට්ටමක් තිබිය හැකිය.",
        "quality_good": "විශේෂ ගුණාත්මක ගැටලුවක් හඳුනාගත නොහැකි විය.",
        "enhancement_title": "රූපයේ ගුණාත්මකභාවය වැඩිදියුණු කිරීම",
        "original": "මුල් රූපය",
        "enhanced": "වැඩිදියුණු කළ රූපය",
        "enhanced_success": "රූපයේ ගුණාත්මකභාවය වැඩිදියුණු කරන ලදී.",
        "not_enhanced": "මෙම රූපයට ස්වයංක්‍රීය වැඩිදියුණු කිරීමක් අවශ්‍ය නොවේ.",
        "blur_notice": "බොඳ වූ රූපයක් ස්වයංක්‍රීයව නිවැරදි කළ නොහැක. නැවත පැහැදිලි රූපයක් ලබාගන්න.",
        "enhancement_brightness": "දීප්තිය වැඩිදියුණු කරන ලදී.",
        "enhancement_exposure": "අධික ආලෝකය පාලනය කරන ලදී.",
        "enhancement_denoise": "රූපයේ ශබ්දය අඩු කරන ලදී.",
        "download_title": "ප්‍රතිඵල බාගත කිරීම",
        "download_image": "හඳුනාගත් රූපය බාගත කරන්න",
        "download_json": "JSON වාර්තාව බාගත කරන්න",
        "download_success": "බාගත කිරීම සඳහා ගොනු සූදානම් කර ඇත."
    },

    "தமிழ்": {
        "subtitle": "அறிவார்ந்த பொருள் அடையாளம் காணும் அமைப்பு",
        "language": "மொழியைத் தேர்ந்தெடுக்கவும்",
        "upload": "படத்தைப் பதிவேற்றவும்",
        "camera": "கமராவைப் பயன்படுத்தவும்",
        "upload_help": "JPG, JPEG, PNG அல்லது WEBP படத்தைத் தேர்ந்தெடுக்கவும்",
        "camera_help": "கமரா மூலம் ஒரு படத்தை எடுக்கவும்",
        "take_photo": "படம் எடுக்கவும்",
        "clear_photo": "படத்தை நீக்கவும்",
        "upload_button": "படத்தைத் தேர்ந்தெடுக்கவும்",
        "analyze": "படத்தைப் பகுப்பாய்வு செய்யவும்",
        "preview": "தேர்ந்தெடுக்கப்பட்ட படம்",
        "processing": "படம் பகுப்பாய்வு செய்யப்படுகிறது...",
        "total": "மொத்தப் பொருட்களின் எண்ணிக்கை",
        "types": "பொருள் வகைகளின் எண்ணிக்கை",
        "counts": "ஒவ்வொரு பொருள் வகையின் எண்ணிக்கை",
        "results": "அடையாளம் காணப்பட்ட பொருட்கள்",
        "output": "அடையாளம் காணப்பட்ட படம்",
        "confidence": "நம்பகத்தன்மை அளவு",
        "no_objects": "இந்தப் படத்தில் எந்தப் பொருளும் அடையாளம் காணப்படவில்லை.",
        "upload_first": "முதலில் ஒரு படத்தைத் தேர்ந்தெடுக்கவும்.",
        "error": "படத்தைப் பகுப்பாய்வு செய்யும்போது பிழை ஏற்பட்டது.",
        "small_image": "படத்தின் அளவு மிகவும் சிறியது.",
        "failed_image": "படத்தைத் திறக்க முடியவில்லை.",
        "duplicate_title": "பட ஒற்றுமைச் சரிபார்ப்பு",
        "exact_duplicate": "இந்தப் படம் ஏற்கனவே பதிவேற்றப்பட்டுள்ளது.",
        "near_duplicate": "இந்தப் படம் ஏற்கனவே பதிவேற்றப்பட்ட படத்தைப் போன்றது.",
        "new_image": "இது ஒரு புதிய படம்.",
        "quality_title": "படத்தின் தரம்",
        "brightness": "பிரகாசம்",
        "blur": "தெளிவு",
        "overexposure": "அதிக ஒளி",
        "noise": "பட இரைச்சல் அளவு",
        "quality_warnings": "படத் தரம் தொடர்பான எச்சரிக்கைகள்",
        "low_brightness": "படம் மிகவும் இருண்டதாக இருக்கலாம்.",
        "high_brightness": "படம் மிகவும் பிரகாசமாக இருக்கலாம்.",
        "blurry_image": "படம் தெளிவற்றதாக இருக்கலாம். தெளிவான படத்தை மீண்டும் எடுக்கவும்.",
        "overexposed_image": "படத்தின் சில பகுதிகளில் அதிக ஒளி உள்ளது.",
        "noisy_image": "படத்தில் தேவையற்ற இரைச்சல் இருக்கலாம்.",
        "quality_good": "குறிப்பிடத்தக்க படத் தரப் பிரச்சினை கண்டறியப்படவில்லை.",
        "enhancement_title": "படத்தின் தர மேம்பாடு",
        "original": "அசல் படம்",
        "enhanced": "மேம்படுத்தப்பட்ட படம்",
        "enhanced_success": "படத்தின் தரம் மேம்படுத்தப்பட்டது.",
        "not_enhanced": "இந்தப் படத்திற்கு தானியங்கி மேம்பாடு தேவையில்லை.",
        "blur_notice": "தெளிவற்ற படத்தை தானாகச் சரிசெய்ய முடியாது. தெளிவான படத்தை மீண்டும் எடுக்கவும்.",
        "enhancement_brightness": "பிரகாசம் மேம்படுத்தப்பட்டது.",
        "enhancement_exposure": "அதிக ஒளி கட்டுப்படுத்தப்பட்டது.",
        "enhancement_denoise": "பட இரைச்சல் குறைக்கப்பட்டது.",
        "download_title": "முடிவுகளைப் பதிவிறக்குதல்",
        "download_image": "அடையாளம் காணப்பட்ட படத்தைப் பதிவிறக்கவும்",
        "download_json": "JSON அறிக்கையைப் பதிவிறக்கவும்",
        "download_success": "பதிவிறக்கக் கோப்புகள் தயாராக உள்ளன."
    }
}


# ==================================================
# APPLICATION HEADER AND LANGUAGE
# ==================================================

st.markdown(
    '<div class="main-title">NETHRA AI</div>',
    unsafe_allow_html=True
)

language = st.selectbox(
    "භාෂාව / மொழி",
    ["සිංහල", "தமிழ்"]
)

T = TEXT[language]


# ==================================================
# CUSTOM CSS
# ==================================================

take_photo_text = T["take_photo"]
clear_photo_text = T["clear_photo"]
upload_button_text = T["upload_button"]

st.markdown(f"""
<style>

/* Background */
.stApp {{
    background: linear-gradient(135deg, #080d27, #17113a, #101b3d);
    color: white;
}}

/* General text */
h1, h2, h3, p, label {{
    color: white !important;
}}

.main-title {{
    text-align: center;
    font-size: 44px;
    font-weight: 900;
    color: #8c9eff;
    letter-spacing: 3px;
    margin-top: 10px;
    margin-bottom: 5px;
}}

.subtitle {{
    text-align: center;
    font-size: 18px;
    color: #c5c9e8;
    margin-bottom: 25px;
}}

/* Main buttons */
div.stButton > button,
div.stDownloadButton > button {{
    background: linear-gradient(90deg, #6558e8, #3186ed);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px 25px;
    font-weight: bold;
    width: 100%;
}}

/* Metrics */
[data-testid="stMetric"] {{
    background: rgba(255,255,255,0.08);
    padding: 18px;
    border-radius: 12px;
    border: 1px solid rgba(140,158,255,0.2);
}}

[data-testid="stMetricValue"] {{
    color: #8cafff;
}}

/* Upload and camera cards */
[data-testid="stFileUploader"],
[data-testid="stCameraInput"] {{
    background: rgba(255,255,255,0.05);
    padding: 12px;
    border-radius: 14px;
    border: 1px solid rgba(140,158,255,0.3);
}}

/* Camera button - keep it visible */
[data-testid="stCameraInput"] button {{
    background: linear-gradient(90deg, #6558e8, #3186ed) !important;
    color: white !important;
    border-radius: 10px !important;
    border: none !important;
    font-size: 15px !important;
    padding: 10px 20px !important;
}}

/* Upload button */
[data-testid="stFileUploaderDropzone"] button {{
    background: linear-gradient(90deg, #6558e8, #3186ed) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-size: 0 !important;
    padding: 10px 20px !important;
}}

[data-testid="stFileUploaderDropzone"] button::after {{
    content: "{upload_button_text}";
    font-size: 14px;
    color: white;
}}

/* Camera button text */
[data-testid="stCameraInput"] button {{
    font-size: 0 !important;
}}

[data-testid="stCameraInput"] button::after {{
    content: "{take_photo_text}";
    font-size: 14px;
    color: white;
}}

/* Hide toolbar and deploy */
[data-testid="stToolbar"] {{
    visibility: hidden !important;
}}

#MainMenu {{
    visibility: hidden !important;
}}

/* Image corners */
[data-testid="stImage"] img {{
    border-radius: 12px;
}}

/* Select box */
[data-baseweb="select"] {{
    background: rgba(255,255,255,0.08);
    border-radius: 10px;
}}

/* Dividers */
hr {{
    border-color: rgba(255,255,255,0.18);
}}

</style>
""", unsafe_allow_html=True)


st.markdown(
    f'<div class="subtitle">{T["subtitle"]}</div>',
    unsafe_allow_html=True
)

st.divider()


# ==================================================
# YOLO MODEL
# ==================================================

@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")


# ==================================================
# FONT LOADING
# ==================================================

def load_label_font(language, size=22):

    if language == "සිංහල":
        font_path = FONT_FOLDER / "NotoSansSinhala.ttf"
    else:
        font_path = FONT_FOLDER / "NotoSansTamil.ttf"

    if not font_path.exists():
        raise FileNotFoundError(f"Font file not found: {font_path}")

    return ImageFont.truetype(
        str(font_path),
        size,
        layout_engine=ImageFont.Layout.RAQM
    )


# ==================================================
# DRAW DETECTION BOXES
# ==================================================

def draw_detections(image, boxes, model, language):

    output_image = image.copy().convert("RGB")
    draw = ImageDraw.Draw(output_image)
    font = load_label_font(language, 24)

    object_counts = Counter()
    detection_details = []

    for box in boxes:

        class_id = int(box.cls[0])
        class_name = model.names[class_id]
        confidence = float(box.conf[0])

        object_counts[class_name] += 1
        object_index = object_counts[class_name]

        native_label = translate_object(class_name, language)
        label = f"{native_label} {object_index}"

        x1, y1, x2, y2 = map(
            int,
            box.xyxy[0].tolist()
        )

        draw.rectangle(
            (x1, y1, x2, y2),
            outline=(0, 229, 255),
            width=4
        )

        text_bbox = draw.textbbox(
            (0, 0),
            label,
            font=font,
            direction="ltr"
        )

        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]

        padding = 8

        box_width = text_width + padding * 2
        box_height = text_height + padding * 2

        label_y = y1 - box_height - 4

        if label_y < 0:
            label_y = y1

        label_x = max(
            0,
            min(x1, output_image.width - box_width)
        )

        draw.rectangle(
            (
                label_x,
                label_y,
                label_x + box_width,
                label_y + box_height
            ),
            fill=(36, 38, 92)
        )

        draw.text(
            (
                label_x + padding - text_bbox[0],
                label_y + padding - text_bbox[1]
            ),
            label,
            font=font,
            fill=(255, 255, 255),
            direction="ltr"
        )

        detection_details.append({
            "label": native_label,
            "index": object_index,
            "confidence": round(confidence, 4),
            "box": {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2
            }
        })

    return output_image, object_counts, detection_details


# ==================================================
# IMAGE INPUT
# ==================================================

col1, col2 = st.columns(2, gap="large")

with col1:

    st.subheader(T["upload"])

    uploaded_file = st.file_uploader(
        T["upload_help"],
        type=["jpg", "jpeg", "png", "webp"],
        key="image_upload"
    )

with col2:

    st.subheader(T["camera"])

    camera_file = st.camera_input(
        T["camera_help"],
        key="camera_capture"
    )


# ==================================================
# SELECT IMAGE
# ==================================================

image_file = (
    uploaded_file
    if uploaded_file is not None
    else camera_file
)

image = None
image_bytes = None
duplicate_status = None

if image_file is not None:

    try:

        image_file.seek(0)
        image_bytes = image_file.getvalue()

        image = Image.open(io.BytesIO(image_bytes))
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")

        if image.width < 50 or image.height < 50:

            st.error(T["small_image"])
            image = None

        else:

            image.thumbnail((1280, 1280))

            duplicate_status = check_duplicate(
                image,
                image_bytes
            )

            st.subheader(T["preview"])

            st.image(
                image,
                use_container_width=True
            )

            st.subheader(T["duplicate_title"])

            if duplicate_status == "exact":
                st.warning(T["exact_duplicate"])

            elif duplicate_status == "near":
                st.warning(T["near_duplicate"])

            else:
                st.success(T["new_image"])

    except Exception as error:

        print("Image loading error:", error)
        st.error(T["failed_image"])
        image = None


st.divider()


# ==================================================
# ANALYZE IMAGE
# ==================================================

if st.button(T["analyze"], use_container_width=True):

    if image is None:

        st.warning(T["upload_first"])

    else:

        try:

            with st.spinner(T["processing"]):

                quality_results = analyze_image_quality(image)

                enhanced_image, was_enhanced, enhancement_methods = (
                    enhance_image(
                        image,
                        quality_results
                    )
                )

                detection_image = (
                    enhanced_image
                    if was_enhanced
                    else image
                )

                model = load_model()

                results = model.predict(
                    source=detection_image,
                    conf=0.4,
                    verbose=False
                )

                result = results[0]
                boxes = result.boxes

                annotated_image, object_counts, detection_details = (
                    draw_detections(
                        detection_image,
                        boxes,
                        model,
                        language
                    )
                )

                total_objects = len(boxes)

                if duplicate_status is None:

                    register_image(
                        image,
                        image_bytes
                    )

            # ==================================================
            # RESULTS
            # ==================================================

            st.divider()
            st.header(T["results"])

            metric1, metric2 = st.columns(2)

            with metric1:
                st.metric(T["total"], total_objects)

            with metric2:
                st.metric(T["types"], len(object_counts))

            # ==================================================
            # IMAGE ENHANCEMENT
            # ==================================================

            st.subheader(T["enhancement_title"])

            if was_enhanced:

                st.success(T["enhanced_success"])

                before_col, after_col = st.columns(2)

                with before_col:
                    st.markdown(f"**{T['original']}**")
                    st.image(image, use_container_width=True)

                with after_col:
                    st.markdown(f"**{T['enhanced']}**")
                    st.image(enhanced_image, use_container_width=True)

                method_text = {
                    "brightness": "enhancement_brightness",
                    "exposure": "enhancement_exposure",
                    "denoise": "enhancement_denoise"
                }

                for method in enhancement_methods:
                    st.write("✓", T[method_text[method]])

            else:

                st.info(T["not_enhanced"])

            if "blurry_image" in quality_results["warnings"]:
                st.warning(T["blur_notice"])

            # ==================================================
            # IMAGE QUALITY
            # ==================================================

            st.subheader(T["quality_title"])

            quality_col1, quality_col2 = st.columns(2)

            with quality_col1:

                st.metric(
                    T["brightness"],
                    quality_results["brightness"]
                )

                st.metric(
                    T["blur"],
                    quality_results["blur_score"]
                )

            with quality_col2:

                st.metric(
                    T["overexposure"],
                    f'{quality_results["overexposure_percentage"]}%'
                )

                st.metric(
                    T["noise"],
                    quality_results["noise_score"]
                )

            warnings = quality_results["warnings"]

            if warnings:

                st.warning(T["quality_warnings"])

                for warning in warnings:
                    st.write("⚠️", T.get(warning, warning))

            else:

                st.success(T["quality_good"])

            # ==================================================
            # OBJECT COUNTS
            # ==================================================

            st.subheader(T["counts"])

            translated_counts = {}

            if object_counts:

                for class_name, count in object_counts.items():

                    native_name = translate_object(
                        class_name,
                        language
                    )

                    translated_counts[native_name] = count

                    st.write(f"{native_name}: {count}")

            else:

                st.info(T["no_objects"])

            # ==================================================
            # ANNOTATED IMAGE
            # ==================================================

            st.subheader(T["output"])

            st.image(
                annotated_image,
                use_container_width=True
            )

            # ==================================================
            # CONFIDENCE DETAILS
            # ==================================================

            if detection_details:

                st.subheader(T["results"])

                for item in detection_details:

                    st.write(
                        f'{item["label"]} '
                        f'{item["index"]} - '
                        f'{T["confidence"]}: '
                        f'{item["confidence"] * 100:.1f}%'
                    )

            # ==================================================
            # IMAGE DOWNLOAD
            # ==================================================

            image_buffer = io.BytesIO()

            annotated_image.save(
                image_buffer,
                format="PNG"
            )

            image_buffer.seek(0)

            # ==================================================
            # JSON REPORT
            # ==================================================

            warning_translations = [
                T.get(warning, warning)
                for warning in warnings
            ]

            duplicate_translation = {
                "exact": T["exact_duplicate"],
                "near": T["near_duplicate"],
                None: T["new_image"]
            }

            json_report = {
                "language": language,
                "total_objects": total_objects,
                "object_types": len(object_counts),
                "counts": translated_counts,
                "objects": detection_details,
                "image_quality": {
                    "brightness": quality_results["brightness"],
                    "blur_score": quality_results["blur_score"],
                    "overexposure_percentage": quality_results[
                        "overexposure_percentage"
                    ],
                    "noise_score": quality_results["noise_score"],
                    "enhanced": was_enhanced,
                    "enhancement_methods": enhancement_methods
                },
                "warnings": warning_translations,
                "duplicate_of": duplicate_translation.get(
                    duplicate_status,
                    T["new_image"]
                )
            }

            json_bytes = json.dumps(
                json_report,
                ensure_ascii=False,
                indent=4
            ).encode("utf-8")

            # ==================================================
            # DOWNLOAD SECTION
            # ==================================================

            st.divider()

            st.subheader(T["download_title"])

            download_col1, download_col2 = st.columns(2)

            with download_col1:

                st.download_button(
                    label=T["download_image"],
                    data=image_buffer.getvalue(),
                    file_name="nethra_detected_image.png",
                    mime="image/png",
                    use_container_width=True
                )

            with download_col2:

                st.download_button(
                    label=T["download_json"],
                    data=json_bytes,
                    file_name="nethra_results.json",
                    mime="application/json",
                    use_container_width=True
                )

            st.success(T["download_success"])

        except Exception as error:
            import traceback

            st.error("Application Error")
            st.code(traceback.format_exc())
