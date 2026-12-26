# ☁️ VisionClear AI
### AI-Based Image De-smoking and De-hazing System for Enhanced Computer Vision

## 📌 Project Overview

VisionClear AI is an AI-based image de-smoking and de-hazing system designed to improve the visibility and clarity of images affected by smoke, haze, fog and atmospheric degradation.

The system combines classical image processing techniques and deep learning to estimate transmission maps and recover clearer images using the atmospheric scattering model.

It provides two processing engines: Guided Dark Channel Prior (DCP) and DehazeNet, allowing users to process images and compare restoration approaches through an interactive Streamlit dashboard.

## 🎯 Objectives

- Improve visibility in smoke- and haze-affected images.
- Implement a deep learning-based de-hazing approach using DehazeNet.
- Develop a classical restoration approach using Dark Channel Prior.
- Compare AI-based and traditional image restoration methods.
- Support image, batch and video processing.
- Evaluate processing time and clarity improvement.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming |
| PyTorch | Deep learning model |
| OpenCV | Image and video processing |
| NumPy | Numerical operations |
| Streamlit | Interactive web dashboard |
| Pandas | Processing history |
| Plotly | Analytics and visualization |
| Matplotlib | Image visualization |

## ⚙️ Methodology

The system provides two image restoration engines.

### 1. Advanced Baseline – Guided Dark Channel Prior (DCP)

- Estimates the dark channel of the input image.
- Estimates atmospheric light.
- Calculates the transmission map using Dark Channel Prior.
- Refines the transmission map using Guided Filtering.
- Recovers the image using the atmospheric scattering model.

### 2. AI Deep Learning – DehazeNet

- Uses a Convolutional Neural Network (CNN).
- Predicts the transmission map from the input image.
- Calibrates the predicted transmission map using the DCP reference.
- Refines the transmission map using Guided Filtering.
- Recovers the image using the atmospheric scattering model.

### Atmospheric Scattering Model

The system uses the atmospheric scattering model:

**I(x) = J(x) × t(x) + A × (1 − t(x))**

Where:

- I(x) = Observed hazy image
- J(x) = Original scene radiance
- t(x) = Transmission map
- A = Atmospheric light

The recovered image is calculated as:

**J(x) = (I(x) − A) / t(x) + A**

## ✨ Key Features

- Single image de-hazing
- Webcam image capture
- Batch image processing
- Video de-hazing
- Two selectable processing engines
- Original and restored image comparison
- Processing time measurement
- Clarity improvement estimation
- Processing history
- PDF case report generation
- Downloadable restored images and videos
- Live analytics dashboard

## 📂 Project Structure

```text
Dehaze_project/
│
├── app.py
├── ai_core.py
├── math_core.py
├── data_utils.py
├── dehaze_ai.py
├── dehaze_baseline.py
├── model.py
├── check_model.py
│
├── images/
│   └── hazy_input.jpg
│
├── requirements.txt
├── README.md
└── .gitignore
```

**Note:** The trained DehazeNet checkpoint (`dehazenet.pth`) is maintained separately and is not included in this public repository.

## 🚀 Installation and Execution

### Prerequisites

- Python 3.10 or compatible version
- pip
- VS Code (recommended)

### 1. Clone the repository

```bash
git clone https://github.com/Reks448/Dehaze_project.git
cd Dehaze_project
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

**macOS / Linux:**

```bash
source venv/bin/activate
```

**Windows:**

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure the AI model

For DehazeNet processing, place the compatible trained checkpoint named `dehazenet.pth` in the project root directory.

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your web browser.

## 📊 Expected Outcomes

- Improved visibility in hazy and smoke-affected images.
- Restored images with enhanced visual clarity.
- Comparison between classical and deep learning approaches.
- Processing performance measurements and analytics.

## 🔮 Future Scope

- Improve restoration quality under dense smoke and complex atmospheric conditions.
- Explore advanced deep learning architectures.
- Optimize the system for real-time video processing.
- Extend the system for deployment on cloud platforms.
- Integrate the restoration system with other computer vision applications.

## 👩‍💻 Project Information

**Project Title:** AI-Based Image De-smoking and De-hazing System for Enhanced Computer Vision

**Project Name:** VisionClear AI

**GitHub Repository:** https://github.com/Reks448/Dehaze_project

**Project Domain:** Artificial Intelligence and Computer Vision

---

*Developed as part of the Major Project.*
