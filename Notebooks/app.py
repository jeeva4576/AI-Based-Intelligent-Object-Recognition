# ==========================================
# AI-Based Intelligent Object Recognition
# Streamlit Application - Project 6
# ==========================================

import streamlit as st

# ==========================================
# Page Configuration
# ==========================================

st.set_page_config(
    page_title="AI-Based Intelligent Object Recognition",
    page_icon="🔍",
    layout="wide"
)

# ==========================================
# Application Title
# ==========================================

st.title("AI-Based Intelligent Object Recognition")
st.caption(
    "Computer Vision-Based Image Classification, "
    "Object Detection and Scene Analysis"
)

# ==========================================
# Multi-Page Navigation
# ==========================================

page = st.sidebar.radio(
    "Navigation",
    [
        "1. Introduction",
        "2. EDA Dashboard",
        "3. Image Classification",
        "4. Object Detection and Counting",
        "5. Explainable AI",
        "6. Model Comparison"
    ]
)

# ==========================================
# PAGE 1 - INTRODUCTION
# ==========================================

if page == "1. Introduction":

    st.header("Project Introduction")

    # Project Overview
    st.subheader("1. Project Overview")

    st.write("""
    This project develops an AI-based intelligent object recognition,
    detection and scene analysis system using Computer Vision.

    The system uses deep learning models to classify objects,
    detect multiple objects in images, identify their locations,
    calculate category-wise object counts and provide visual
    explanations using Grad-CAM.
    """)

    st.divider()

    # Dataset Description
    st.subheader("2. Dataset Description")

    st.write("""
    The project uses the Microsoft COCO 2017 dataset.

    Five object categories were selected for this project:
    """)

    dataset_info = {
        "Category": [
            "Bottle",
            "Cup",
            "Bowl",
            "Dining Table",
            "Book"
        ],
        "COCO Category ID": [
            44, 47, 51, 67, 84
        ],
        "Training Images": [
            20465, 20465, 20465, 20465, 20465
        ]
    }

    st.dataframe(
        {
            "Category": dataset_info["Category"],
            "COCO Category ID": dataset_info["COCO Category ID"]
        },
        use_container_width=True,
        hide_index=True
    )

    st.write("**Prepared dataset split:**")

    col1, col2, col3 = st.columns(3)

    col1.metric("Training Images", "20,465")
    col2.metric("Validation Images", "1,119")
    col3.metric("Testing Images", "5,117")

    st.write("""
    Object annotations were filtered to retain the five selected
    categories. Object crops were also prepared for the
    classification models.
    """)

    st.divider()

    # Business Use Cases
    st.subheader("3. Business Use Cases")

    st.markdown("""
    - **Retail and Inventory Management:** Identify and count
      products in images.
    - **Smart Home Applications:** Recognize household objects
      and understand image contents.
    - **Automated Visual Inspection:** Detect multiple objects
      and identify their locations.
    - **Image Content Analysis:** Classify objects and analyze
      visual scenes.
    """)

    st.divider()

    # System Architecture
    st.subheader("4. System Architecture")

    st.markdown("""
    **Input Image**

    ↓

    **Image Preprocessing**

    ↓

    **Deep Learning Models**

    - Custom CNN – Image Classification
    - EfficientNet-B0 – Pretrained Image Classification
    - YOLO11n – Object Detection

    ↓

    **Prediction and Scene Analysis**

    - Object Classification
    - Confidence Scores
    - Bounding Boxes
    - Category-wise Object Counting
    - Relative Object Positions

    ↓

    **Grad-CAM Explainability**

    ↓

    **Streamlit Application Output**
    """)

# ==========================================
# PAGE 2 - EDA DASHBOARD
# ==========================================

elif page == "2. EDA Dashboard":

    import os
    import json
    import random
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    from PIL import Image, ImageEnhance
    from torchvision import transforms

    # Project paths
    PROJECT_DIR = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )

    DATASET_DIR = os.path.join(
        PROJECT_DIR, "Dataset", "Processed"
    )

    TEST_IMAGE_DIR = os.path.join(
        DATASET_DIR, "test"
    )

    TEST_ANNOTATION_FILE = os.path.join(
        DATASET_DIR,
        "Annotations",
        "test",
        "instances_test_filtered.json"
    )

    # Category mapping
    CATEGORY_NAMES = {
        44: "bottle",
        47: "cup",
        51: "bowl",
        67: "dining table",
        84: "book"
    }

    st.header("Exploratory Data Analysis")

    # ======================================
    # 1. DATASET OVERVIEW
    # ======================================

    st.subheader("Dataset Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric("Training Images", "20,465")
    c2.metric("Validation Images", "1,119")
    c3.metric("Testing Images", "5,117")

    st.divider()

    # ======================================
    # 2. IMAGE CLASS DISTRIBUTION
    # ======================================

    st.subheader("Image Class Distribution")

    category_data = pd.DataFrame({
        "Category": [
            "Bottle", "Cup", "Bowl",
            "Dining Table", "Book"
        ],
        "Training": [
            19299, 16597, 11508, 12643, 19949
        ],
        "Testing": [
            5043, 4053, 2850, 3071, 4766
        ],
        "Validation": [
            1025, 899, 626, 697, 1161
        ]
    })

    st.dataframe(
        category_data,
        use_container_width=True,
        hide_index=True
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    category_data.set_index("Category").plot(
        kind="bar",
        ax=ax
    )

    ax.set_title("Object Annotation Distribution")
    ax.set_xlabel("Object Category")
    ax.set_ylabel("Number of Annotations")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Dataset Split")

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # ======================================
    # 3. IMAGE DIMENSIONS AND OBJECT COUNTS
    # ======================================

    st.subheader("Image Dimensions Analysis")

    dimensions_data = pd.DataFrame({
        "Dataset": ["Training", "Testing", "Validation"],
        "Average Width": [580.58, 579.89, 576.69],
        "Average Height": [488.03, 486.01, 488.15],
        "Average Aspect Ratio": [1.24, 1.25, 1.24]
    })

    st.dataframe(
        dimensions_data,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Object Count Analysis")

    object_data = pd.DataFrame({
        "Dataset": ["Training", "Testing", "Validation"],
        "Images": [20465, 5117, 1119],
        "Average Objects": [3.91, 3.87, 3.94],
        "Minimum Objects": [1, 1, 1],
        "Maximum Objects": [37, 30, 28],
        "Median Objects": [2, 2, 2]
    })

    st.dataframe(
        object_data,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # ======================================
    # 4. SAMPLE IMAGES AND ANNOTATIONS
    # ======================================

    st.subheader("Sample Images and Annotations")

    if (
        os.path.exists(TEST_ANNOTATION_FILE)
        and os.path.exists(TEST_IMAGE_DIR)
    ):

        with open(TEST_ANNOTATION_FILE, "r") as file:
            annotation_data = json.load(file)

        image_records = annotation_data["images"]
        annotations = annotation_data["annotations"]

        image_lookup = {
            item["id"]: item for item in image_records
        }

        image_names = {
            item["file_name"]: item["id"]
            for item in image_records
        }

        selected_filename = st.selectbox(
            "Select a sample image",
            list(image_names.keys())
        )

        image_id = image_names[selected_filename]

        image_path = os.path.join(
            TEST_IMAGE_DIR,
            selected_filename
        )

        sample_annotations = [
            item for item in annotations
            if item["image_id"] == image_id
        ]

        sample_image = Image.open(image_path).convert("RGB")

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.imshow(sample_image)

        for item in sample_annotations:

            x, y, width, height = item["bbox"]

            category = CATEGORY_NAMES.get(
                item["category_id"], "Unknown"
            )

            rect = patches.Rectangle(
                (x, y),
                width,
                height,
                linewidth=2,
                edgecolor="lime",
                facecolor="none"
            )

            ax.add_patch(rect)

            ax.text(
                x,
                max(y - 5, 0),
                category,
                color="white",
                fontsize=9,
                bbox=dict(facecolor="green", alpha=0.8)
            )

        ax.axis("off")

        st.pyplot(fig)
        plt.close(fig)

        st.write(
            "**Number of annotated objects:**",
            len(sample_annotations)
        )

        annotation_table = []

        for item in sample_annotations:

            annotation_table.append({
                "Category": CATEGORY_NAMES.get(
                    item["category_id"], "Unknown"
                ),
                "Bounding Box": item["bbox"]
            })

        st.dataframe(
            pd.DataFrame(annotation_table),
            use_container_width=True,
            hide_index=True
        )

    else:
        st.error(
            "Test image or annotation file was not found. "
            "Please verify the dataset folder structure."
        )

    st.divider()

    # ======================================
    # 5. IMAGE AUGMENTATION VISUALIZATION
    # ======================================

    st.subheader("Image Augmentation Visualization")

    if (
        os.path.exists(TEST_IMAGE_DIR)
        and "image_path" in locals()
        and os.path.exists(image_path)
    ):

        original_image = Image.open(
            image_path
        ).convert("RGB")

        augmented_image = transforms.RandomHorizontalFlip(
            p=1.0
        )(original_image)

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                original_image,
                caption="Original Image",
                use_container_width=True
            )

        with col2:
            st.image(
                augmented_image,
                caption="Horizontal Flip Augmentation",
                use_container_width=True
            )

        st.caption(
            "Training augmentation: Random Horizontal Flip. "
            "The validation and testing images are not augmented."
        )

    else:
        st.info(
            "Select a sample image above to view its augmentation."
        )
# ==========================================
# PAGE 3 - IMAGE CLASSIFICATION
# ==========================================

elif page == "3. Image Classification":

    st.header("Image Classification")

    st.write(
        "Upload an image to identify individual objects "
        "using YOLO11n and classify each detected object "
        "using a trained classification model."
    )

    # ======================================
    # MODEL CONFIGURATION
    # ======================================

    import os
    import torch
    import torch.nn as nn
    import pandas as pd

    from PIL import Image, ImageDraw
    from torchvision import transforms
    from torchvision.models import efficientnet_b0

    PROJECT_DIR = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )

    MODEL_DIR = os.path.join(
        PROJECT_DIR, "Model_Checkpoints"
    )

    CLASS_NAMES = [
        "bottle",
        "cup",
        "bowl",
        "dining table",
        "book"
    ]

    DEVICE = torch.device("cpu")

    # ======================================
    # CUSTOM CNN ARCHITECTURE
    # ======================================

    class CustomCNN(nn.Module):

        def __init__(self, num_classes=5):

            super().__init__()

            self.features = nn.Sequential(
                nn.Conv2d(3, 32, 3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),

                nn.Conv2d(32, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),

                nn.Conv2d(64, 128, 3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),

                nn.Conv2d(128, 256, 3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),

                nn.AdaptiveAvgPool2d((1, 1))
            )

            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(0.35),
                nn.Linear(256, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(0.25),
                nn.Linear(128, num_classes)
            )

        def forward(self, x):
            return self.classifier(self.features(x))

    # ======================================
    # LOAD CLASSIFICATION MODELS
    # ======================================

    @st.cache_resource
    def load_classification_model(model_name):

        if model_name == "EfficientNet-B0-T3":

            checkpoint_path = os.path.join(
                MODEL_DIR,
                "efficientnet_T3_best.pth"
            )

            model = efficientnet_b0(weights=None)

            in_features = model.classifier[1].in_features

            model.classifier[1] = nn.Linear(
                in_features, len(CLASS_NAMES)
            )

        else:

            checkpoint_path = os.path.join(
                MODEL_DIR,
                "custom_cnn_best.pth"
            )

            model = CustomCNN(len(CLASS_NAMES))

        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=False
        )

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True
        )

        model.to(DEVICE)
        model.eval()

        return model

    # ======================================
    # LOAD YOLO11n
    # ======================================

    @st.cache_resource
    def load_yolo_detector():

        from ultralytics import YOLO

        yolo_path = os.path.join(
            MODEL_DIR,
            "yolo11n.pt"
        )

        return YOLO(yolo_path)

    # ======================================
    # CLASSIFICATION PREPROCESSING
    # ======================================

    classification_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # ======================================
    # INPUT IMAGE
    # ======================================

    st.subheader("Upload Image")

    uploaded_file = st.file_uploader(
        "Choose JPG or PNG image",
        type=["jpg", "jpeg", "png"],
        key="page3_classification"
    )

    # ======================================
    # MODEL SELECTION
    # ======================================

    st.subheader("Select Classification Model")

    model_choice = st.selectbox(
        "Classification Model",
        [
            "EfficientNet-B0-T3",
            "Custom CNN"
        ]
    )

    # ======================================
    # OBJECT DETECTION AND CLASSIFICATION
    # ======================================

    if uploaded_file is not None:

        original_image = Image.open(
            uploaded_file
        ).convert("RGB")

        st.subheader("Original Uploaded Image")

        st.image(
            original_image,
            use_container_width=True
        )

        try:

            classifier = load_classification_model(
                model_choice
            )

            detector = load_yolo_detector()

            # YOLO object detection
            detection_results = detector.predict(
                source=original_image,
                conf=0.25,
                save=False,
                verbose=False
            )

            detection_result = detection_results[0]

            st.divider()

            st.subheader("Object Classification Results")

            classified_objects = []

            if (
                detection_result.boxes is not None
                and len(detection_result.boxes) > 0
            ):

                for index, box in enumerate(
                    detection_result.boxes
                ):

                    class_id = int(box.cls.item())

                    yolo_category = detector.names[class_id]

                    # Retain only five project categories
                    if yolo_category not in CLASS_NAMES:
                        continue

                    # Extract object crop
                    x1, y1, x2, y2 = map(
                        int,
                        box.xyxy[0].tolist()
                    )

                    x1 = max(0, x1)
                    y1 = max(0, y1)

                    x2 = min(original_image.width, x2)
                    y2 = min(original_image.height, y2)

                    object_crop = original_image.crop(
                        (x1, y1, x2, y2)
                    )

                    if object_crop.width == 0 or object_crop.height == 0:
                        continue

                    # Classify individual crop
                    input_tensor = classification_transform(
                        object_crop
                    ).unsqueeze(0).to(DEVICE)

                    with torch.inference_mode():

                        outputs = classifier(input_tensor)

                        probabilities = torch.softmax(
                            outputs, dim=1
                        )[0]

                    predicted_index = int(
                        torch.argmax(probabilities).item()
                    )

                    predicted_category = CLASS_NAMES[
                        predicted_index
                    ]

                    confidence = float(
                        probabilities[predicted_index].item()
                    ) * 100

                    classified_objects.append({
                        "Object": index + 1,
                        "YOLO Category": yolo_category,
                        "Predicted Category": predicted_category,
                        "Confidence (%)": round(confidence, 2),
                        "Bounding Box": [x1, y1, x2, y2],
                        "Crop": object_crop
                    })

            # ==================================
            # DISPLAY CLASSIFICATION RESULTS
            # ==================================

            if classified_objects:

                st.success(
                    f"{len(classified_objects)} selected object(s) "
                    "classified successfully."
                )

                for item in classified_objects:

                    with st.container(border=True):

                        col1, col2 = st.columns([1, 2])

                        with col1:

                            st.image(
                                item["Crop"],
                                caption=f"Object {item['Object']}"
                            )

                        with col2:

                            st.markdown(
                                f"### {item['Predicted Category'].title()}"
                            )

                            st.metric(
                                "Classification Confidence",
                                f"{item['Confidence (%)']:.2f}%"
                            )

                            st.caption(
                                f"YOLO detected: {item['YOLO Category']}"
                            )

                            st.progress(
                                item["Confidence (%)"] / 100
                            )

                # ==================================
                # RESULTS TABLE
                # ==================================

                st.divider()

                st.subheader("Classification Summary")

                results_df = pd.DataFrame([
                    {
                        "Object": item["Object"],
                        "YOLO Category": item["YOLO Category"],
                        "Predicted Category": item["Predicted Category"],
                        "Confidence (%)": item["Confidence (%)"]
                    }
                    for item in classified_objects
                ])

                st.dataframe(
                    results_df,
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.warning(
                    "No objects from the five selected "
                    "project categories were detected."
                )

        except Exception as e:

            st.error(
                f"Classification failed: {e}"
            )

    else:

        st.info(
            "Upload an image to begin object classification."
        )


# ==========================================
# PAGE 4 - OBJECT DETECTION AND COUNTING
# ==========================================

elif page == "4. Object Detection and Counting":

    import os
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    from PIL import Image, ImageDraw
    from collections import Counter
    from PIL import Image

    st.header("Object Detection and Counting")

    st.write(
        "Detect multiple objects, visualize their bounding boxes, "
        "calculate category-wise counts and identify relative positions."
    )

    # ======================================
    # MODEL CONFIGURATION
    # ======================================

    PROJECT_DIR = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )

    MODEL_DIR = os.path.join(
        PROJECT_DIR, "Model_Checkpoints"
    )

    CLASS_NAMES = [
        "bottle",
        "cup",
        "bowl",
        "dining table",
        "book"
    ]

    # ======================================
    # LOAD YOLO11n
    # ======================================

    @st.cache_resource
    def load_detection_model():

        from ultralytics import YOLO

        model_path = os.path.join(
            MODEL_DIR,
            "yolo11n.pt"
        )

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"YOLO11n checkpoint not found: {model_path}"
            )

        return YOLO(model_path)

    # ======================================
    # IMAGE INPUT
    # ======================================

    st.subheader("Image Input")

    uploaded_file = st.file_uploader(
        "Upload JPG or PNG image",
        type=["jpg", "jpeg", "png"],
        key="page4_detection"
    )

    if uploaded_file is not None:

        original_image = Image.open(
            uploaded_file
        ).convert("RGB")

        st.image(
            original_image,
            caption="Original Input Image",
            use_container_width=True
        )

        try:

            detector = load_detection_model()

            # ==================================
            # OBJECT DETECTION
            # ==================================

            with st.spinner("Detecting objects..."):

                results = detector.predict(
                    source=original_image,
                    conf=0.25,
                    save=False,
                    verbose=False
                )

            result = results[0]

            detection_records = []

            if (
                result.boxes is not None
                and len(result.boxes) > 0
            ):

                for box in result.boxes:

                    class_id = int(box.cls.item())

                    category = detector.names[class_id]

                    # Retain selected project categories
                    if category not in CLASS_NAMES:
                        continue

                    confidence = (
                        float(box.conf.item()) * 100
                    )

                    x1, y1, x2, y2 = map(
                        float,
                        box.xyxy[0].tolist()
                    )

                    # Object center
                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2

                    # Relative horizontal position
                    if center_x < original_image.width / 3:
                        horizontal = "Left"

                    elif center_x > (
                        original_image.width * 2 / 3
                    ):
                        horizontal = "Right"

                    else:
                        horizontal = "Center"

                    # Relative vertical position
                    if center_y < original_image.height / 3:
                        vertical = "Top"

                    elif center_y > (
                        original_image.height * 2 / 3
                    ):
                        vertical = "Bottom"

                    else:
                        vertical = "Middle"

                    detection_records.append({
                        "Category": category,
                        "Confidence (%)": round(
                            confidence, 2
                        ),
                        "X1": round(x1, 2),
                        "Y1": round(y1, 2),
                        "X2": round(x2, 2),
                        "Y2": round(y2, 2),
                        "Horizontal Position": horizontal,
                        "Vertical Position": vertical
                    })

            # ==================================
            # DISPLAY DETECTION RESULTS
            # ==================================

            st.divider()

            st.subheader("Detection Summary")

            total_objects = len(detection_records)

            st.metric(
                "Total Selected Objects Detected",
                total_objects
            )

            if total_objects > 0:

                # ==================================
                # BOUNDING BOX VISUALIZATION
                # ==================================

                st.subheader(
                    "Bounding-Box Visualization"
                )

                visualized_image = original_image.copy()

                draw = ImageDraw.Draw(visualized_image)

                for record in detection_records:

                    x1 = int(record["X1"])
                    y1 = int(record["Y1"])
                    x2 = int(record["X2"])
                    y2 = int(record["Y2"])

                    label = (
                        f'{record["Category"]} '
                        f'{record["Confidence (%)"]:.2f}%'
                    )

                    draw.rectangle(
                        [x1, y1, x2, y2],
                        outline="lime",
                        width=4
                    )

                    draw.text(
                        (x1, max(y1 - 18, 0)),
                        label,
                        fill="lime"
                    )

                st.image(
                    visualized_image,
                    caption="YOLO11n Selected Object Detections",
                    use_container_width=True
                )

                # ==================================
                # CATEGORY-WISE COUNTING
                # ==================================

                st.divider()

                st.subheader(
                    "Category-Wise Object Counting"
                )

                category_counts = Counter(
                    record["Category"]
                    for record in detection_records
                )

                count_df = pd.DataFrame({
                    "Category": CLASS_NAMES,
                    "Detected Count": [
                        category_counts.get(
                            category, 0
                        )
                        for category in CLASS_NAMES
                    ]
                })

                col1, col2 = st.columns(2)

                with col1:

                    st.dataframe(
                        count_df,
                        use_container_width=True,
                        hide_index=True
                    )

                with col2:

                    st.bar_chart(
                        count_df.set_index("Category")
                    )

                # ==================================
                # RELATIVE OBJECT POSITIONS
                # ==================================

                st.divider()

                st.subheader(
                    "Relative Object Position"
                )

                position_df = pd.DataFrame([
                    {
                        "Object": index + 1,
                        "Category": record["Category"],
                        "Horizontal Position":
                            record["Horizontal Position"],
                        "Vertical Position":
                            record["Vertical Position"]
                    }
                    for index, record
                    in enumerate(detection_records)
                ])

                st.dataframe(
                    position_df,
                    use_container_width=True,
                    hide_index=True
                )

                # ==================================
                # DOWNLOADABLE RESULTS
                # ==================================

                st.divider()

                st.subheader(
                    "Download Prediction Results"
                )

                csv_data = pd.DataFrame(
                    detection_records
                ).to_csv(index=False).encode("utf-8")

                st.download_button(
                    label="Download Detection Results (CSV)",
                    data=csv_data,
                    file_name="object_detection_results.csv",
                    mime="text/csv"
                )

            else:

                st.warning(
                    "No objects belonging to the five selected "
                    "categories were detected in this image."
                )

        except Exception as e:

            st.error(
                f"Object detection failed: {e}"
            )

    else:

        st.info(
            "Upload an image to begin object detection and counting."
        )

# ==========================================
# PAGE 5 - EXPLAINABLE AI (GRAD-CAM)
# ==========================================        

elif page == "5. Explainable AI":

    import streamlit as st
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision.models as models
    import torchvision.transforms as transforms
    import numpy as np
    import cv2

    from PIL import Image
    from ultralytics import YOLO
    from pathlib import Path

    st.subheader("Explainable AI - Grad-CAM")

    # --------------------------------------------------
    # 1. Project paths and model configuration
    # --------------------------------------------------

    PROJECT_DIR = Path(__file__).resolve().parent.parent

    MODEL_DIR = PROJECT_DIR / "Model_Checkpoints"

    YOLO_PATH = MODEL_DIR / "yolo11n.pt"

    CUSTOM_CNN_PATH = MODEL_DIR / "custom_cnn_best.pth"

    EFFICIENTNET_PATH = MODEL_DIR / "efficientnet_T3_best.pth"

    CLASS_NAMES = [
        "bottle",
        "cup",
        "bowl",
        "dining table",
        "book"
    ]

    CLASS_DEVICE = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # --------------------------------------------------
    # 2. Custom CNN architecture (same as training)
    # --------------------------------------------------

    class CustomCNN(nn.Module):

        def __init__(self, num_classes=5):

            super().__init__()

            self.features = nn.Sequential(

                nn.Conv2d(3, 32, 3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),

                nn.Conv2d(32, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),

                nn.Conv2d(64, 128, 3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),

                nn.Conv2d(128, 256, 3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),

                nn.AdaptiveAvgPool2d((1, 1))
            )

            self.classifier = nn.Sequential(

                nn.Flatten(),
                nn.Dropout(0.35),
                nn.Linear(256, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(0.25),
                nn.Linear(128, num_classes)
            )

        def forward(self, x):

            x = self.features(x)

            x = self.classifier(x)

            return x

    # --------------------------------------------------
    # 3. Classification preprocessing (same as Page 3)
    # --------------------------------------------------

    classification_transform = transforms.Compose([

        transforms.Resize((224, 224)),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # --------------------------------------------------
    # 4. Load selected classification model
    # --------------------------------------------------

    @st.cache_resource
    def load_gradcam_classifier(model_name):

        if model_name == "Custom CNN":

            model = CustomCNN(num_classes=5)

            checkpoint_path = CUSTOM_CNN_PATH

            target_layer = model.features[-3]

        else:

            model = models.efficientnet_b0(weights=None)

            model.classifier[1] = nn.Linear(
                model.classifier[1].in_features,
                5
            )

            checkpoint_path = EFFICIENTNET_PATH

            target_layer = model.features[-1]

        if not checkpoint_path.exists():

            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=CLASS_DEVICE,
            weights_only=False
        )

        if isinstance(checkpoint, dict):

            if "model_state_dict" in checkpoint:
                state_dict = checkpoint["model_state_dict"]

            elif "state_dict" in checkpoint:
                state_dict = checkpoint["state_dict"]

            else:
                state_dict = checkpoint

        else:

            state_dict = checkpoint

        model.load_state_dict(state_dict)

        model = model.to(CLASS_DEVICE)

        model.eval()

        return model, target_layer

    # --------------------------------------------------
    # 5. Grad-CAM generation
    # --------------------------------------------------

    def generate_gradcam(model, input_tensor, target_layer):

        activation_data = {}

        def forward_hook(module, inputs, output):

            activation_data["features"] = output

            output.retain_grad()

        hook = target_layer.register_forward_hook(
            forward_hook
        )

        model.zero_grad(set_to_none=True)

        # Forward pass
        outputs = model(input_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        predicted_index = outputs.argmax(dim=1).item()

        confidence = probabilities[
            0, predicted_index
        ].item()

        # Backward pass for predicted category
        score = outputs[0, predicted_index]

        score.backward()

        feature_maps = activation_data["features"]

        gradients = feature_maps.grad

        # Calculate channel weights
        weights = gradients.mean(
            dim=(2, 3),
            keepdim=True
        )

        # Weighted feature maps
        cam = torch.sum(
            weights * feature_maps,
            dim=1
        )

        cam = F.relu(cam)

        # Resize heatmap
        cam = F.interpolate(
            cam.unsqueeze(1),
            size=(224, 224),
            mode="bilinear",
            align_corners=False
        )

        cam = cam.squeeze().detach().cpu().numpy()

        # Normalize heatmap
        cam -= cam.min()

        if cam.max() > 0:

            cam /= cam.max()

        hook.remove()

        return predicted_index, confidence, cam

    # --------------------------------------------------
    # 6. Load YOLO detector
    # --------------------------------------------------

    @st.cache_resource
    def load_gradcam_detector():

        if not YOLO_PATH.exists():

            raise FileNotFoundError(
                f"YOLO model not found: {YOLO_PATH}"
            )

        return YOLO(str(YOLO_PATH))

    # --------------------------------------------------
    # 7. Image upload and model selection
    # --------------------------------------------------

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
        key="gradcam_image"
    )

    selected_model = st.selectbox(
        "Select Classification Model",
        [
            "EfficientNet-B0-T3",
            "Custom CNN"
        ],
        key="gradcam_classifier"
    )

    # --------------------------------------------------
    # 8. Detection, classification and Grad-CAM
    # --------------------------------------------------

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Original Input Image",
            use_container_width=True
        )

        try:

            with st.spinner(
                "Loading models and analysing the image..."
            ):

                detector = load_gradcam_detector()

                classifier, target_layer = (
                    load_gradcam_classifier(selected_model)
                )

                # YOLO object detection
                detection_results = detector.predict(
                    image,
                    imgsz=640,
                    conf=0.25,
                    verbose=False
                )

                result = detection_results[0]

                if result.boxes is None or len(result.boxes) == 0:

                    st.warning(
                        "No objects detected in the uploaded image."
                    )

                else:

                    # Keep only the five project categories
                    project_categories = {
                        "bottle",
                        "cup",
                        "bowl",
                        "dining table",
                        "book"
                    }

                    detected_objects = []

                    for box in result.boxes:

                        yolo_class = int(box.cls.item())

                        yolo_category = result.names[
                            yolo_class
                        ].lower()

                        if yolo_category not in project_categories:

                            continue

                        x1, y1, x2, y2 = map(
                            int,
                            box.xyxy[0].tolist()
                        )

                        # Extract individual object crop
                        crop = image.crop(
                            (x1, y1, x2, y2)
                        )

                        if crop.width == 0 or crop.height == 0:

                            continue

                        detected_objects.append({

                            "crop": crop,

                            "yolo_category": yolo_category,

                            "yolo_confidence": float(
                                box.conf.item()
                            )
                        })

                    if not detected_objects:

                        st.warning(
                            "No objects from the five selected "
                            "project categories were detected."
                        )

                    else:

                        st.success(
                            f"{len(detected_objects)} project "
                            "object(s) detected."
                        )

                        # Process each detected object
                        for index, obj in enumerate(
                            detected_objects,
                            start=1
                        ):

                            crop = obj["crop"]

                            input_tensor = (
                                classification_transform(crop)
                                .unsqueeze(0)
                                .to(CLASS_DEVICE)
                            )

                            # Generate prediction and Grad-CAM
                            predicted_index, confidence, heatmap = (
                                generate_gradcam(
                                    classifier,
                                    input_tensor,
                                    target_layer
                                )
                            )

                            predicted_category = CLASS_NAMES[
                                predicted_index
                            ]

                            # Prepare original crop
                            original_crop = np.array(
                                crop.resize((224, 224))
                            )

                            # Convert heatmap to colour
                            heatmap_uint8 = np.uint8(
                                255 * heatmap
                            )

                            heatmap_color = cv2.applyColorMap(
                                heatmap_uint8,
                                cv2.COLORMAP_JET
                            )

                            heatmap_color = cv2.cvtColor(
                                heatmap_color,
                                cv2.COLOR_BGR2RGB
                            )

                            # Create overlay
                            overlay = cv2.addWeighted(
                                original_crop,
                                0.6,
                                heatmap_color,
                                0.4,
                                0
                            )

                            # ----------------------------------
                            # Display object explanation
                            # ----------------------------------

                            st.markdown(
                                f"### Object {index}"
                            )

                            col1, col2, col3 = st.columns(3)

                            with col1:

                                st.image(
                                    original_crop,
                                    caption="Original Object Crop",
                                    use_container_width=True
                                )

                            with col2:

                                st.image(
                                    heatmap,
                                    caption="Grad-CAM Heatmap",
                                    clamp=True,
                                    use_container_width=True
                                )

                            with col3:

                                st.image(
                                    overlay,
                                    caption="Grad-CAM Overlay",
                                    use_container_width=True
                                )

                            # Prediction details
                            st.write(
                                f"**YOLO Category:** "
                                f"{obj['yolo_category'].title()}"
                            )

                            st.write(
                                f"**Classifier Prediction:** "
                                f"{predicted_category.title()}"
                            )

                            st.write(
                                f"**Classification Confidence:** "
                                f"{confidence:.2%}"
                            )

                            st.write(
                                f"**YOLO Detection Confidence:** "
                                f"{obj['yolo_confidence']:.2%}"
                            )

                            if predicted_category != obj["yolo_category"]:

                                st.info(
                                    "YOLO detection and classifier "
                                    "predictions differ for this object."
                                )

                            st.caption(
                                "Grad-CAM highlights image regions "
                                "that contributed to the classifier's "
                                "prediction. Warm colours indicate "
                                "stronger activation."
                            )

                            st.divider()

        except Exception as e:

            st.error(
                f"Error while generating Grad-CAM: {e}"
            )

# ==========================================
# PAGE 6 - MODEL COMPARISON
# ==========================================

elif page == "6. Model Comparison":

    import os
    import pandas as pd
    import matplotlib.pyplot as plt
    import numpy as np

    st.header("Model Comparison")

    PROJECT_DIR = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )

    OUTPUT_DIR = os.path.join(
        PROJECT_DIR, "Training_Outputs"
    )

    CLASSIFICATION_COMPARISON_FILE = os.path.join(
        OUTPUT_DIR, "final_classification_model_comparison.csv"
    )

    PROJECT_SUMMARY_FILE = os.path.join(
        OUTPUT_DIR, "final_project_performance_summary.csv"
    )

    YOLO_SUMMARY_FILE = os.path.join(
        OUTPUT_DIR, "yolo11n_detection_performance_summary.csv"
    )

    MODEL_SELECTION_FILE = os.path.join(
        OUTPUT_DIR, "final_model_selection_justification.csv"
    )

    CONCLUSION_FILE = os.path.join(
        OUTPUT_DIR, "final_project_conclusion.txt"
    )

    REQUIRED_FILES = [
        CLASSIFICATION_COMPARISON_FILE,
        PROJECT_SUMMARY_FILE,
        YOLO_SUMMARY_FILE,
        MODEL_SELECTION_FILE,
        CONCLUSION_FILE
    ]

    missing_files = [
        os.path.basename(file)
        for file in REQUIRED_FILES
        if not os.path.exists(file)
    ]

    if missing_files:
        st.error(
            "The following result files were not found in "
            "the Training_Outputs folder: "
            + ", ".join(missing_files)
        )

    else:

        classification_df = pd.read_csv(
            CLASSIFICATION_COMPARISON_FILE
        )

        project_summary_df = pd.read_csv(
            PROJECT_SUMMARY_FILE
        )

        yolo_df = pd.read_csv(
            YOLO_SUMMARY_FILE
        )

        selection_df = pd.read_csv(
            MODEL_SELECTION_FILE
        )

        # ======================================
        # 1. CLASSIFICATION MODEL COMPARISON
        # ======================================

        st.subheader("1. Classification Model Performance")

        st.dataframe(
            classification_df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Note: Custom CNN was evaluated on the validation split, "
            "while EfficientNet-B0 and EfficientNet-B0-T3 were "
            "evaluated on the test split. Interpret this comparison "
            "with the different evaluation splits in mind."
        )

        chart_df = classification_df.copy()
        chart_df["Accuracy (%)"] = chart_df["Accuracy"] * 100
        chart_df["Macro F1 (%)"] = chart_df["Macro F1"] * 100

        fig, ax = plt.subplots(figsize=(9, 5))

        chart_df.set_index("Model")[
            ["Accuracy (%)", "Macro F1 (%)"]
        ].plot(kind="bar", ax=ax)

        ax.set_title("Classification Accuracy and Macro F1-Score")
        ax.set_ylabel("Score (%)")
        ax.set_xlabel("Model")
        ax.set_ylim(0, 100)
        ax.tick_params(axis="x", rotation=0)
        ax.legend(title="Metric")
        fig.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        st.divider()

        # ======================================
        # 2. FINAL CLASSIFICATION TEST METRICS
        # ======================================

        st.subheader("2. Selected Classification Model - Test Metrics")

        t3_row = classification_df[
            classification_df["Model"] == "EfficientNet-B0-T3"
        ]

        if not t3_row.empty:

            t3_accuracy = float(
                t3_row.iloc[0]["Accuracy"]
            ) * 100

            t3_f1 = float(
                t3_row.iloc[0]["Macro F1"]
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "EfficientNet-B0-T3 Test Accuracy",
                f"{t3_accuracy:.2f}%"
            )

            col2.metric(
                "EfficientNet-B0-T3 Macro F1-Score",
                f"{t3_f1:.4f}"
            )

        st.divider()

        # ======================================
        # 3. CONFUSION MATRIX
        # ======================================

        st.subheader("3. EfficientNet-B0-T3 Confusion Matrix")

        confusion_matrix = np.array([
            [3599, 665, 113, 72, 594],
            [446, 2738, 404, 72, 393],
            [75, 532, 1908, 136, 199],
            [64, 110, 237, 2322, 338],
            [252, 253, 126, 191, 3944]
        ])

        class_names = [
            "Bottle",
            "Cup",
            "Bowl",
            "Dining Table",
            "Book"
        ]

        fig, ax = plt.subplots(figsize=(8, 6))

        image = ax.imshow(
            confusion_matrix,
            interpolation="nearest"
        )

        ax.set_title("EfficientNet-B0-T3 - Test Confusion Matrix")
        fig.colorbar(image, ax=ax)

        ax.set(
            xticks=np.arange(len(class_names)),
            yticks=np.arange(len(class_names)),
            xticklabels=class_names,
            yticklabels=class_names,
            xlabel="Predicted Category",
            ylabel="Actual Category"
        )

        plt.setp(
            ax.get_xticklabels(),
            rotation=35,
            ha="right",
            rotation_mode="anchor"
        )

        threshold = confusion_matrix.max() / 2

        for row in range(confusion_matrix.shape[0]):
            for col in range(confusion_matrix.shape[1]):
                ax.text(
                    col,
                    row,
                    format(confusion_matrix[row, col], "d"),
                    ha="center",
                    va="center",
                    color=(
                        "white"
                        if confusion_matrix[row, col] > threshold
                        else "black"
                    )
                )

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "Rows represent actual categories and columns represent "
            "predicted categories."
        )

        st.divider()

        # ======================================
        # 4. OBJECT DETECTION PERFORMANCE
        # ======================================

        st.subheader("4. Object Detection Performance - YOLO11n")

        yolo_row = yolo_df.iloc[0]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Precision",
            f"{float(yolo_row['Precision']) * 100:.2f}%"
        )

        col2.metric(
            "Recall",
            f"{float(yolo_row['Recall']) * 100:.2f}%"
        )

        col3.metric(
            "mAP@50",
            f"{float(yolo_row['mAP@50']) * 100:.2f}%"
        )

        col4, col5, col6 = st.columns(3)

        col4.metric(
            "mAP@50:95",
            f"{float(yolo_row['mAP@50:95']) * 100:.2f}%"
        )

        col5.metric(
            "Counting MAE",
            f"{float(yolo_row['Counting MAE']):.4f}"
        )

        col6.metric(
            "Inference Time",
            f"{float(yolo_row['Average Inference Time (ms/image)']):.2f} ms"
        )

        st.dataframe(
            yolo_df,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # ======================================
        # 5. FINAL MODEL SELECTION
        # ======================================

        st.subheader("5. Final Model Selection and Justification")

        st.dataframe(
            selection_df,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # ======================================
        # 6. PROJECT CONCLUSION
        # ======================================

        st.subheader("6. Project Conclusion")

        with open(
            CONCLUSION_FILE,
            "r",
            encoding="utf-8"
        ) as file:
            conclusion_text = file.read()

        st.text(conclusion_text)