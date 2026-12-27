import hashlib
import json
import imagehash

from pathlib import Path


# -------------------------------
# DUPLICATE DATABASE
# -------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

HISTORY_FOLDER = BASE_DIR / "history"

DATABASE_FILE = HISTORY_FOLDER / "duplicates.json"

HISTORY_FOLDER.mkdir(exist_ok=True)


# -------------------------------
# LOAD DATABASE
# -------------------------------

def load_database():

    if not DATABASE_FILE.exists():
        return []

    try:
        with open(DATABASE_FILE, "r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        return []


# -------------------------------
# EXACT DUPLICATE CHECK
# -------------------------------

def calculate_md5(image_bytes):

    return hashlib.md5(image_bytes).hexdigest()


# -------------------------------
# NEAR DUPLICATE CHECK
# -------------------------------

def calculate_phash(image):

    return str(imagehash.phash(image.convert("RGB")))


# -------------------------------
# CHECK DUPLICATES
# -------------------------------

def check_duplicate(image, image_bytes):

    database = load_database()

    current_md5 = calculate_md5(image_bytes)

    current_phash = imagehash.phash(image.convert("RGB"))

    for record in database:

        if record["md5"] == current_md5:

            return "exact"

        previous_phash = imagehash.hex_to_hash(
            record["phash"]
        )

        difference = current_phash - previous_phash

        if difference <= 6:

            return "near"

    return None


# -------------------------------
# REGISTER NEW IMAGE
# -------------------------------

def register_image(image, image_bytes):

    database = load_database()

    current_md5 = calculate_md5(image_bytes)

    current_phash = calculate_phash(image)

    for record in database:

        if record["md5"] == current_md5:
            return

    database.append({

        "md5": current_md5,

        "phash": current_phash

    })

    with open(DATABASE_FILE, "w", encoding="utf-8") as file:

        json.dump(
            database,
            file,
            indent=4
        )