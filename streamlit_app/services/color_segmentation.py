import numpy as np
import mediapipe as mp
from PIL import Image
from sklearn.cluster import KMeans


mp_selfie_segmentation = mp.solutions.selfie_segmentation
segmenter = mp_selfie_segmentation.SelfieSegmentation(model_selection=1)


# Segment clothing area
def segment_garment(pil_image):

    img = np.array(pil_image)

    results = segmenter.process(img)

    if results.segmentation_mask is None:
        return None, None

    mask = results.segmentation_mask > 0.2

    segmented = img.copy()
    segmented[~mask] = [255, 255, 255]

    return Image.fromarray(segmented), img[mask]


# Dominant color clustering
def extract_dominant_colors(clothing_pixels, clusters=3):

    if clothing_pixels is None or len(clothing_pixels) == 0:
        return []

    kmeans = KMeans(n_clusters=clusters, n_init=10)
    kmeans.fit(clothing_pixels)

    colors = kmeans.cluster_centers_.astype(int)

    return colors.tolist()
