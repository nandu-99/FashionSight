import os
from PIL import Image
import numpy as np

from services.clip_ranker import score_images_with_prompt


# Paths
DEMO_RECOMMENDATIONS_DIR = "demo_recommendations"

DEMO_MAP = {
    "image1.png": "image2",
    "image2.png": "image3",
    "image3.png": "image2",
    "image4.png": "image1"
}


def build_tone_prompt(tone):

    tone = tone.lower()

    if tone == "fair":
        return "pastel soft color outfit suitable for fair skin"
    if tone == "light":
        return "neutral color outfit suitable for light skin"
    if tone == "dark":
        return "bright bold color outfit suitable for dark skin"

    return "fashion outfit"


def build_fit_prompt():
    # generic fit inference (no skeleton heuristics)
    return "well fitted modern casual outfit"


def build_color_prompt(colors):

    if not colors:
        return "color coordinated fashion outfit"

    main_color = colors[0]
    rgb = f"rgb({main_color[0]}, {main_color[1]}, {main_color[2]})"
    return f"outfit with similar tone to {rgb.lower()}"


def recommend_static(
        uploaded_filename,
        skin_tone=None,
        dominant_colors=None,
        top_k=5):

    if uploaded_filename not in DEMO_MAP:
        return []

    folder = DEMO_MAP[uploaded_filename]
    rec_dir = os.path.join(DEMO_RECOMMENDATIONS_DIR, folder)

    if not os.path.exists(rec_dir):
        return []

    # Load all candidate images
    image_objs = []

    for f in os.listdir(rec_dir):
        try:
            img = Image.open(os.path.join(rec_dir, f)).convert("RGB")
            image_objs.append(img)
        except:
            continue

    if not image_objs:
        return []

    # Build ranking prompts
    tone_prompt = build_tone_prompt(skin_tone)
    fit_prompt = build_fit_prompt()
    color_prompt = build_color_prompt(dominant_colors)

    # Score images against prompts
    tone_scores = score_images_with_prompt(image_objs, tone_prompt)
    fit_scores = score_images_with_prompt(image_objs, fit_prompt)
    color_scores = score_images_with_prompt(image_objs, color_prompt)

    # Weighted ranking
    final_scores = (
            0.40 * tone_scores +
            0.30 * fit_scores +
            0.30 * color_scores
    )

    ranked_idx = np.argsort(final_scores)[::-1]

    results = [image_objs[i] for i in ranked_idx[:top_k]]

    return results
