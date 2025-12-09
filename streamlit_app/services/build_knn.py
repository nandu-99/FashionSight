from pathlib import Path
import joblib
import numpy as np
from sklearn.neighbors import NearestNeighbors


MODEL_DIR = Path("models")

KNN_PATH = MODEL_DIR / "clip_knn.pkl"
FEATURES_PATH = MODEL_DIR / "clip_image_features.npy"


def ensure_knn():

    if KNN_PATH.exists():
        return

    print("Building KNN index...")

    features = np.load(FEATURES_PATH)

    knn = NearestNeighbors(n_neighbors=10, metric="cosine")
    knn.fit(features)

    joblib.dump(knn, KNN_PATH)

    print("KNN model built")
