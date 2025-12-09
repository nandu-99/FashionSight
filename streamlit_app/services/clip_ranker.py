import torch
import clip
from PIL import Image
import numpy as np

# Load CLIP
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL, PREPROCESS = clip.load("ViT-B/32", device=DEVICE)


# Score a list of PIL images against a text prompt
def score_images_with_prompt(images, prompt):

    texts = clip.tokenize([prompt]).to(DEVICE)

    with torch.no_grad():
        text_features = MODEL.encode_text(texts)

    scores = []

    for img in images:
        image_input = PREPROCESS(img).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            image_features = MODEL.encode_image(image_input)

        similarity = torch.cosine_similarity(
            image_features, text_features
        ).item()

        scores.append(similarity)

    return np.array(scores)
