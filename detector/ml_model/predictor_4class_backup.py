import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from pathlib import Path

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

CLASS_NAMES = [
    "ai_generated_video",
    "edited_or_manipulated",
    "face_deepfake",
    "raw_footage"
]

MODEL_PATH = (
    Path(__file__).parent /
    "weights" /
    "video_authenticity_model.pth"
)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

model = models.efficientnet_b0(weights=None)

in_features = model.classifier[1].in_features

model.classifier = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(in_features, 4)
)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )
)

model.to(DEVICE)
model.eval()


def predict_face(face_image_path):

    image = Image.open(
        face_image_path
    ).convert("RGB")

    image = transform(image)

    image = image.unsqueeze(0)

    image = image.to(DEVICE)

    with torch.no_grad():

        outputs = model(image)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        probabilities = (
            probabilities
            .cpu()
            .numpy()[0]
        )

    result = {}

    for index, class_name in enumerate(CLASS_NAMES):

        result[class_name] = float(
            probabilities[index]
        )

    return result


def predict_video_multiclass(feature_summary):
    return {
        "ai_generated_video": 0.25,
        "edited_or_manipulated": 0.25,
        "face_deepfake": 0.25,
        "raw_footage": 0.25,
    }