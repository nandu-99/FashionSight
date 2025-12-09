import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.preprocessing import image

from pathlib import Path

from services.assets_downloader import prepare_assets
prepare_assets()


# Load model once
MODEL_PATH = Path("models/efficientnet_finetuned_v5.keras")
MODEL = load_model(MODEL_PATH)


# Class labels
CLASS_LABELS = [
    "Dark",
    "Light",
    "Fair"
]

# Predict function
def predict_skin_tone(face_pil_img):

    img = face_pil_img.resize((224, 224))

    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    preds = MODEL.predict(img_array)

    idx = np.argmax(preds[0])
    confidence = float(np.max(preds[0]))

    return CLASS_LABELS[idx], confidence
