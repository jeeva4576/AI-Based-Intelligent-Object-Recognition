# %%pip install ultralytics

from ultralytics import YOLO

# %%
import torch
import os

MODEL_DIR = r"E:\Data Science\vscode\AI_Object_Recognition\Model_Checkpoints"

checkpoint_path = os.path.join(
    MODEL_DIR,
    "efficientnet_T3_best.pth"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=False
)

print("===== CHECKPOINT STRUCTURE =====")

for key, value in checkpoint.items():
    if isinstance(value, dict):
        print(f"\n{key}: Dictionary")
        print("Number of entries:", len(value))

        if key == "model_state_dict":
            print("\nFirst 15 parameter names:")
            for parameter_name in list(value.keys())[:15]:
                print(parameter_name)

    else:
        print(f"{key}: {value}")
# %%

print("===== EFFICIENTNET-B0 T3 CONFIGURATION =====")

for key, value in checkpoint["config"].items():
    print(f"{key}: {value}")

print("\n===== CLASSIFIER LAYER DETAILS =====")

state_dict = checkpoint["model_state_dict"]

for key, value in state_dict.items():
    if key.startswith("classifier"):
        print(f"{key}: {tuple(value.shape)}")

print("\n===== FINAL CHECKPOINT PARAMETERS =====")

for key in list(state_dict.keys())[-10:]:
    print(key, tuple(state_dict[key].shape))
# %%

import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0

# Device configuration
DEVICE = torch.device("cpu")

# Five project categories
CLASS_NAMES = [
    "bottle",
    "cup",
    "bowl",
    "dining table",
    "book"
]

# Create EfficientNet-B0 architecture
efficientnet_model = efficientnet_b0(weights=None)

# Replace classifier with our trained 5-class layer
in_features = efficientnet_model.classifier[1].in_features

efficientnet_model.classifier[1] = nn.Linear(
    in_features,
    len(CLASS_NAMES)
)

# Load trained T3 weights
efficientnet_model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

# Prepare model for inference
efficientnet_model = efficientnet_model.to(DEVICE)
efficientnet_model.eval()

print("===== EFFICIENTNET-B0-T3 LOADED SUCCESSFULLY =====")
print("Architecture: EfficientNet-B0")
print("Configuration:", checkpoint["config"]["name"])
print("Number of classes:", len(CLASS_NAMES))
print("Class names:", CLASS_NAMES)
print("Best validation accuracy:",
      f"{checkpoint['best_val_accuracy']:.2f}%")
print("Model device:", DEVICE)

# Verify output dimensions
dummy_input = torch.randn(1, 3, 224, 224)

with torch.inference_mode():
    output = efficientnet_model(dummy_input)

print("\nOutput shape:", output.shape)
print("Expected output shape: torch.Size([1, 5])")
# %%

# Image preprocessing for EfficientNet-B0-T3

from torchvision import transforms

efficientnet_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

print("EfficientNet preprocessing configured successfully!")
print("Input image size: 224 x 224")
print("Normalization: ImageNet mean and standard deviation")
print("Number of output classes:", len(CLASS_NAMES))
# %%
# Test image classification

from PIL import Image

# Select a sample image from your processed dataset
image_path = r"E:\Data Science\vscode\AI_Object_Recognition\Dataset\Processed\test"

print("Test image folder:", image_path)
print("Folder exists:", os.path.exists(image_path))

# %%
# Select sample image

image_extensions = (".jpg", ".jpeg", ".png")

image_files = sorted([
    f for f in os.listdir(image_path)
    if f.lower().endswith(image_extensions)
])

print("Total available images:", len(image_files))

if image_files:
    sample_image_path = os.path.join(
        image_path,
        image_files[0]
    )

    sample_image = Image.open(sample_image_path).convert("RGB")

    print("Selected image:", image_files[0])
    print("Image dimensions:", sample_image.size)
else:
    print("No image files found in the test folder.")

# %%
# EfficientNet-B0-T3 prediction

input_tensor = efficientnet_transform(sample_image).unsqueeze(0)

with torch.inference_mode():
    logits = efficientnet_model(input_tensor)
    probabilities = torch.softmax(logits, dim=1)

predicted_index = probabilities.argmax(dim=1).item()
predicted_category = CLASS_NAMES[predicted_index]
confidence = probabilities[0, predicted_index].item() * 100

print("===== EFFICIENTNET-B0-T3 PREDICTION =====")
print("Image:", os.path.basename(sample_image_path))
print("Predicted Category:", predicted_category)
print(f"Confidence: {confidence:.2f}%")

print("\nAll category probabilities:")
for category, probability in zip(CLASS_NAMES, probabilities[0]):
    print(f"{category}: {probability.item() * 100:.2f}%")


# %%
# Load YOLO11n in the current session
yolo_model = YOLO(
    os.path.join(MODEL_DIR, "yolo11n.pt")
)
print("YOLO11n loaded successfully!")

# %%
# YOLO11n object detection

yolo_results = yolo_model.predict(
    source=sample_image_path,
    conf=0.25,
    save=False,
    verbose=False
)

result = yolo_results[0]

print("===== YOLO11n DETECTION RESULTS =====")

if result.boxes is not None and len(result.boxes) > 0:

    for box in result.boxes:
        class_id = int(box.cls.item())
        category = yolo_model.names[class_id]
        confidence = float(box.conf.item()) * 100

        print(f"Object: {category}")
        print(f"Confidence: {confidence:.2f}%")
        print("-" * 30)

else:
    print("No objects detected.")

print("Total detected objects:", len(result.boxes))

# %%
# Filter YOLO detections to the five selected project categories

SELECTED_CATEGORIES = [
    "bottle",
    "cup",
    "bowl",
    "dining table",
    "book"
]

filtered_detections = []

for box in result.boxes:
    class_id = int(box.cls.item())
    category = yolo_model.names[class_id]

    if category in SELECTED_CATEGORIES:
        confidence = float(box.conf.item()) * 100
        filtered_detections.append({
            "category": category,
            "confidence": confidence,
            "bbox": box.xyxy[0].tolist()
        })

print("===== FILTERED PROJECT DETECTIONS =====")

for detection in filtered_detections:
    print(
        f"Object: {detection['category']} | "
        f"Confidence: {detection['confidence']:.2f}%"
    )

print("\nTotal selected objects detected:", len(filtered_detections))

# %%
# Visualize filtered project detections

import cv2
import matplotlib.pyplot as plt

visualized_image = cv2.imread(sample_image_path)

for detection in filtered_detections:
    x1, y1, x2, y2 = map(int, detection["bbox"])

    label = (
        f"{detection['category']} "
        f"{detection['confidence']:.2f}%"
    )

    cv2.rectangle(
        visualized_image,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    cv2.putText(
        visualized_image,
        label,
        (x1, max(y1 - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

visualized_image = cv2.cvtColor(
    visualized_image,
    cv2.COLOR_BGR2RGB
)

plt.figure(figsize=(10, 7))
plt.imshow(visualized_image)
plt.title("YOLO11n - Selected Project Object Detection")
plt.axis("off")
plt.show()

# %%
# Category-wise object counting

from collections import Counter

category_counts = Counter(
    detection["category"]
    for detection in filtered_detections
)

print("===== CATEGORY-WISE OBJECT COUNT =====")

for category in SELECTED_CATEGORIES:
    print(f"{category}: {category_counts.get(category, 0)}")

print("\nTotal selected objects:", sum(category_counts.values()))

# %%
# Relative position analysis of detected objects

image_width, image_height = sample_image.size

print("===== RELATIVE OBJECT POSITIONS =====")

for detection in filtered_detections:

    x1, y1, x2, y2 = detection["bbox"]

    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    horizontal_position = (
        "Left" if center_x < image_width / 3
        else "Right" if center_x > 2 * image_width / 3
        else "Center"
    )

    vertical_position = (
        "Top" if center_y < image_height / 3
        else "Bottom" if center_y > 2 * image_height / 3
        else "Middle"
    )

    print(f"Object: {detection['category']}")
    print(f"Horizontal position: {horizontal_position}")
    print(f"Vertical position: {vertical_position}")
    print("-" * 30)

# %%
