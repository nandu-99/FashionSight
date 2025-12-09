# FashionSight – AI-Powered Fashion Analysis

FashionSight is a Streamlit-based application that analyzes a full-body image to:

* Detect **pose landmarks**
* Extract and predict **skin tone**
* Perform **garment segmentation**
* Detect **dominant outfit colors**
* Generate **static outfit recommendations**

> ⚠️ **Note:**
> Currently, recommendations work **only with demo images** (`image1.jpg`, `image2.jpg`, `image3.jpg`, `image4.jpg`).
> The full training dataset (~23 GB) could not be loaded within project constraints, so real-time large-scale recommendations are not enabled yet.

---

## Features

* Face detection and skin tone classification
* Pose visualization using MediaPipe
* Garment segmentation and color extraction
* Static recommendation engine (demo-based)
* Clean, professional Streamlit UI

---

## Setup & Run

```bash
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows

pip install -r requirements.txt
streamlit run app.py
```

Then open the URL shown in the terminal (usually `http://localhost:8501`).

---

## Usage

* Upload one of the demo images:

  * `image1.jpg`
  * `image2.jpg`
  * `image3.jpg`
  * `image4.jpg`

* The app shows full analysis along with recommendations.

For other images, analysis runs, but recommendations may not appear.

---
