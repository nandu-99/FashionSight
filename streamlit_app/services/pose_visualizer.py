import cv2
import numpy as np
import mediapipe as mp
from PIL import Image


mp_pose = mp.solutions.pose
pose_model = mp_pose.Pose(
    static_image_mode=True,
    model_complexity=1,
    min_detection_confidence=0.5
)

mp_draw = mp.solutions.drawing_utils


# Select only major joints (no fingers, no face mesh)
BODY_LANDMARKS = [
    mp_pose.PoseLandmark.LEFT_SHOULDER,
    mp_pose.PoseLandmark.RIGHT_SHOULDER,
    mp_pose.PoseLandmark.LEFT_ELBOW,
    mp_pose.PoseLandmark.RIGHT_ELBOW,
    mp_pose.PoseLandmark.LEFT_HIP,
    mp_pose.PoseLandmark.RIGHT_HIP,
    mp_pose.PoseLandmark.LEFT_KNEE,
    mp_pose.PoseLandmark.RIGHT_KNEE,
    mp_pose.PoseLandmark.LEFT_ANKLE,
    mp_pose.PoseLandmark.RIGHT_ANKLE,
]


BODY_CONNECTIONS = [
    (mp_pose.PoseLandmark.LEFT_SHOULDER, mp_pose.PoseLandmark.RIGHT_SHOULDER),
    (mp_pose.PoseLandmark.LEFT_SHOULDER, mp_pose.PoseLandmark.LEFT_ELBOW),
    (mp_pose.PoseLandmark.RIGHT_SHOULDER, mp_pose.PoseLandmark.RIGHT_ELBOW),
    (mp_pose.PoseLandmark.LEFT_SHOULDER, mp_pose.PoseLandmark.LEFT_HIP),
    (mp_pose.PoseLandmark.RIGHT_SHOULDER, mp_pose.PoseLandmark.RIGHT_HIP),
    (mp_pose.PoseLandmark.LEFT_HIP, mp_pose.PoseLandmark.RIGHT_HIP),
    (mp_pose.PoseLandmark.LEFT_HIP, mp_pose.PoseLandmark.LEFT_KNEE),
    (mp_pose.PoseLandmark.RIGHT_HIP, mp_pose.PoseLandmark.RIGHT_KNEE),
    (mp_pose.PoseLandmark.LEFT_KNEE, mp_pose.PoseLandmark.LEFT_ANKLE),
    (mp_pose.PoseLandmark.RIGHT_KNEE, mp_pose.PoseLandmark.RIGHT_ANKLE),
]


# Draw filtered skeleton
def draw_pose_landmarks(pil_image):

    img = np.array(pil_image)
    results = pose_model.process(img)

    if not results.pose_landmarks:
        return None

    h, w, _ = img.shape
    annotated = img.copy()
    lm = results.pose_landmarks.landmark

    points = {}

    for landmark in BODY_LANDMARKS:
        pt = lm[landmark.value]
        if pt.visibility < 0.5:
            continue
        
        cx, cy = int(pt.x * w), int(pt.y * h)
        points[landmark] = (cx, cy)
        cv2.circle(annotated, (cx, cy), 6, (0, 255, 0), -1)

    for connection in BODY_CONNECTIONS:
        if connection[0] in points and connection[1] in points:
            cv2.line(
                annotated,
                points[connection[0]],
                points[connection[1]],
                (0, 255, 0),
                3
            )

    return Image.fromarray(annotated)
