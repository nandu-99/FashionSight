
import streamlit as st
import numpy as np
import mediapipe as mp
import time
from PIL import Image
from services.skin_tone_predictor import predict_skin_tone
from services.pose_visualizer import draw_pose_landmarks
from services.color_segmentation import segment_garment, extract_dominant_colors
from services.recommender import recommend_static

# Professional monochrome styling
st.set_page_config(
    page_title="FashionSight",
    page_icon="👗",
    layout="wide"
)

# Custom CSS for professional, minimal UI
st.markdown("""
<style>
    /* Main container */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }
    
    /* Headers */
    h1 {
        font-size: 2.5rem !important;
        font-weight: 600 !important;
        color: #1a1a1a !important;
        margin-bottom: 0.5rem !important;
    }
    
    h3 {
        font-size: 0.9rem !important;
        font-weight: 600 !important;
        color: #4a4a4a !important;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 1.5rem !important;
        margin-bottom: 0.8rem !important;
    }
    
    /* Remove default streamlit styling */
    .stMarkdown p {
        color: #6a6a6a;
        font-size: 0.95rem;
    }
    
    /* File uploader */
    .stFileUploader {
        background: #fafafa;
        border: 2px dashed #d0d0d0;
        border-radius: 8px;
        padding: 2rem;
    }
    
    /* Success/Warning boxes */
    .stSuccess, .stWarning {
        background: #fafafa !important;
        border-left: 3px solid #333 !important;
        padding: 0.75rem 1rem !important;
    }
    
    /* Images */
    img {
        border-radius: 4px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }
    
    /* Divider */
    hr {
        margin: 2rem 0;
        border: none;
        border-top: 1px solid #e0e0e0;
    }
    
    /* Spinner */
    .stSpinner > div {
        border-top-color: #333 !important;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.title("FashionSight")
st.markdown("AI-Powered Fashion Analysis & Recommendations")

# Face detector
mp_face_detection = mp.solutions.face_detection
face_detector = mp_face_detection.FaceDetection(
    model_selection=1,
    min_detection_confidence=0.6
)

# Face Detection & Crop Function
def detect_and_crop_face(pil_image):
    rgb = np.array(pil_image)
    results = face_detector.process(rgb)
    if not results.detections:
        return None
    h, w, _ = rgb.shape
    boxes = []
    for det in results.detections:
        b = det.location_data.relative_bounding_box
        boxes.append((b.width * b.height, b))
    _, bbox = max(boxes, key=lambda x: x[0])
    x = int(bbox.xmin * w)
    y = int(bbox.ymin * h)
    bw = int(bbox.width * w)
    bh = int(bbox.height * h)
    pad = int(0.20 * bw)
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(w, x + bw + pad)
    y2 = min(h, y + bh + pad)
    face_crop = rgb[y1:y2, x1:x2]
    if face_crop.size == 0:
        return None
    return Image.fromarray(face_crop)

# Upload section
st.markdown("---")
uploaded_file = st.file_uploader(
    "Upload a full-body photo",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed"
)

if uploaded_file:
    uploaded_filename = uploaded_file.name
    
    with st.spinner("Analyzing image..."):
        time.sleep(0.6)
        full_image = Image.open(uploaded_file).convert("RGB")
        face_crop = detect_and_crop_face(full_image)
        pose_overlay = draw_pose_landmarks(full_image)
        segmented_img, garment_pixels = segment_garment(full_image)
        colors = extract_dominant_colors(garment_pixels)
    
    # Two-column layout for compact display
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.markdown("### Original Image")
        st.image(full_image, width='stretch')
        
        if pose_overlay:
            st.markdown("### Body Analysis")
            st.image(pose_overlay, width='stretch')
    
    with col2:
        # Face & Skin Tone
        if face_crop:
            st.markdown("### Skin Tone Analysis")
            tone, conf = predict_skin_tone(face_crop)
            col_a, col_b = st.columns([1, 2])
            with col_a:
                st.image(face_crop, width=120)
            with col_b:
                st.success(f"**{tone}**")
                st.caption(f"Confidence: {conf * 100:.1f}%")
        else:
            st.warning("Face not detected")
        
        # Garment Segmentation
        if segmented_img:
            st.markdown("### Garment Detection")
            st.image(segmented_img, width='stretch')
        
        # Dominant Colors
        if colors:
            st.markdown("### Outfit Colors")
            color_cols = st.columns(len(colors))
            for i, color in enumerate(colors):
                swatch = np.zeros((60, 60, 3), dtype=np.uint8)
                swatch[:] = color
                color_cols[i].image(swatch, width='stretch')
    
    # Recommendations section
    st.markdown("---")
    st.markdown("### Recommended Outfits")
    
    with st.spinner("Finding best matches..."):
        recs = recommend_static(
            uploaded_filename,
            skin_tone=tone if face_crop else None,
            dominant_colors=colors,
            top_k=8
        )
    
    if recs:
        rec_cols = st.columns(4, gap="medium")
        for i, img in enumerate(recs):
            rec_cols[i % 4].image(img, width='stretch')
    else:
        st.warning("Upload a demo image (demo1.jpg, demo2.jpg, demo3.jpg) to see recommendations")

else:
    # Empty state
    st.markdown("""
    <div style='text-align: center; padding: 4rem 2rem; color: #888;'>
        <p style='font-size: 1.1rem; margin-bottom: 0.5rem;'>No image uploaded</p>
        <p style='font-size: 0.9rem;'>Upload a full-body photo to begin analysis</p>
    </div>
    """, unsafe_allow_html=True)
