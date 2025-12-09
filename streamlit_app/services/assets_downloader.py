import kagglehub
import shutil
import os
from pathlib import Path


MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)


# Download skin tone CNN
def download_skin_tone_model():

    dest = MODELS_DIR / "efficientnet_finetuned_v5.keras"

    if dest.exists():
        return dest

    print("Downloading skin tone model...")
    model_path = kagglehub.model_download(
        "vivekananda99/images-model/keras/default"
    )

    for f in os.listdir(model_path):
        if f.endswith(".keras") or f.endswith(".h5"):
            shutil.copy(os.path.join(model_path, f), dest)
            print("Skin tone model downloaded")
            return dest

    raise FileNotFoundError("Skin tone model file not found")


# Download fashion rec dataset artifacts
def download_recommender_assets():

    files = {
        "clip_image_features.npy": None,
        "fashion_metadata.csv": None,
    }

    for f in files:
        if not (MODELS_DIR / f).exists():
            print("Downloading recommendation assets...")
            base_path = kagglehub.dataset_download(
                "vivekananda99/fashion-recommendation-features"
            )
            for root, _, file_list in os.walk(base_path):
                for file in file_list:
                    if file in files:
                        shutil.copy(os.path.join(root, file), MODELS_DIR / file)
                        print(f"Downloaded {file}")
            break

    return


# Ensure everything downloaded
def prepare_assets():

    download_skin_tone_model()
    download_recommender_assets()
