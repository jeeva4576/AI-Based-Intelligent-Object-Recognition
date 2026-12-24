# AI-Based Intelligent Object Recognition, Detection and Scene Analysis System Using Computer Vision

## GitHub Repository

🔗 **Repository:** https://github.com/jeeva4576/AI-Based-Intelligent-Object-Recognition

## Run the Streamlit Application

Clone the repository:

```bash
git clone https://github.com/jeeva4576/AI-Based-Intelligent-Object-Recognition.git
cd AI-Based-Intelligent-Object-Recognition
```

Install the required dependencies and configure the dataset and model checkpoint folders as described below.

Launch the application:

```bash
python -m streamlit run Notebooks/app.py
```

---

## Project Overview
# AI-Based Intelligent Object Recognition, Detection and Scene Analysis System Using Computer Vision

This project develops an AI-based intelligent computer vision system that performs object classification, object detection, object counting, scene analysis and model interpretability.

The application integrates Custom CNN, EfficientNet-B0-T3 and YOLO11n models into an interactive six-page Streamlit application.

## Project Objectives

- Classify selected objects using deep learning.
- Detect multiple objects in an image.
- Visualize object locations using bounding boxes.
- Perform category-wise object counting.
- Identify relative object positions within an image.
- Explain classification predictions using Grad-CAM.
- Compare classification and object detection model performance.

## Dataset

**Dataset:** Microsoft COCO 2017

Five object categories were selected:

| Category | COCO Category ID |
|---|---:|
| Bottle | 44 |
| Cup | 47 |
| Bowl | 51 |
| Dining Table | 67 |
| Book | 84 |

### Dataset Split

| Dataset | Number of Images |
|---|---:|
| Training | 20,465 |
| Validation | 1,119 |
| Testing | 5,117 |
| **Total** | **26,701** |

The dataset was filtered to retain the five selected categories. Object crops were prepared for classification model training.

## Technologies Used

- Python
- PyTorch
- Torchvision
- Ultralytics YOLO
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Streamlit
- Google Colab
- Visual Studio Code
- Git and GitHub

## Deep Learning Models

### 1. Custom CNN

A custom Convolutional Neural Network developed for five-category object classification.

### 2. EfficientNet-B0-T3

A pretrained EfficientNet-B0 architecture fine-tuned using hyperparameter tuning.

### 3. YOLO11n

A pretrained YOLO11n model used for multi-object detection, bounding-box visualization and scene analysis. Predictions were filtered to the five selected project categories.

## Model Performance

### Classification – EfficientNet-B0-T3

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | 73.35% |
| Macro Precision | 0.7371 |
| Macro Recall | 0.7285 |
| Macro F1-Score | 0.7309 |

### Object Detection – YOLO11n

| Evaluation Metric | Result |
|---|---:|
| Precision | 52.46% |
| Recall | 43.99% |
| mAP@50 | 44.85% |
| mAP@50:95 | 30.50% |
| Object Counting MAE | 0.5460 |

*Note: Classification and object detection metrics were evaluated using their respective evaluation procedures and datasets.*

## Streamlit Application – Six Pages

1. **Introduction:** Project overview, dataset description, business use cases and system architecture.
2. **EDA Dashboard:** Dataset distribution, image dimensions, object count analysis, sample annotations and augmentation visualization.
3. **Image Classification:** YOLO-based object localization followed by individual object classification using the selected classification model.
4. **Object Detection and Counting:** Bounding-box visualization, category-wise object counts, relative object positions and downloadable prediction results.
5. **Explainable AI:** Grad-CAM visualizations showing image regions influencing classification predictions.
6. **Model Comparison:** Classification model comparison, confusion matrix, YOLO11n performance and final model selection.

## Project Architecture

```text
Input Image
    |
    v
Image Preprocessing
    |
    v
YOLO11n Object Detection
    |
    +--------------------------+
    |                          |
    v                          v
Object Cropping          Object Detection
    |                    and Scene Analysis
    v
Classification Model
    |
    +--------------------------+
    |                          |
    v                          v
Predicted Category        Grad-CAM
and Confidence            Visualization
    |
    v
Streamlit Application
```

## Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/jeeva4576/AI-Based-Intelligent-Object-Recognition.git
cd AI-Based-Intelligent-Object-Recognition
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install streamlit torch torchvision ultralytics pillow opencv-python matplotlib numpy pandas
```

### 4. Download Required Project Files

The dataset, trained model checkpoints and training evaluation outputs are maintained separately in Google Drive to keep the GitHub repository lightweight.

Download the required files and place them in the following folders:

- `Dataset/Processed/`
- `Model_Checkpoints/`
- `Training_Outputs/`

**Google Drive resources:** [Add your shared Google Drive link here]

Required model checkpoints:

- `efficientnet_T3_best.pth`
- `custom_cnn_best.pth`
- `yolo11n.pt`

The application also requires the Page 2 annotation file and the evaluation CSV and conclusion files used by Page 6.

### 5. Run the Streamlit Application

From the project root:

```bash
python -m streamlit run Notebooks/app.py
```

## Project Folder Structure

```text
AI_Object_Recognition/
|
|-- Dataset/
|   |-- Processed/
|
|-- Model_Checkpoints/
|   |-- efficientnet_T3_best.pth
|   |-- custom_cnn_best.pth
|   |-- yolo11n.pt
|   |-- custom_cnn_best.pth
|
|-- Training_Outputs/
|
|-- Notebooks/
|   |-- 01_COCO_Dataset_Inspection_Organized_E_Drive_ResumeSafe.ipynb
|   |-- 02_Model_Training_Colab_FullData.ipynb
|   |-- 02_Model_Training_Organized.ipynb
|   |-- app.py
|   |-- verify_models.py
|
|-- .gitignore
|-- README.md
```

## Final Model Selection

- **Image Classification:** EfficientNet-B0-T3, based on its test accuracy and macro F1-score.
- **Object Detection and Scene Analysis:** YOLO11n Pretrained.

## Conclusion

The project demonstrates an integrated computer vision workflow combining image classification, object detection, object counting, scene analysis and model interpretability.

The completed Streamlit application provides an interactive interface for exploring and testing the developed computer vision system.

## Author

**JeevanKumar**

GitHub: https://github.com/jeeva4576

## Repository

https://github.com/jeeva4576/AI-Based-Intelligent-Object-Recognition