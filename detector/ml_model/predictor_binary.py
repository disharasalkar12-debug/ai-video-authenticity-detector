import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from pathlib import Path

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

CLASS_NAMES = [
    "deepfake",
    "real"
]

MODEL_PATH = (
    Path(__file__).parent /
    "weights" /
    "deepfake_binary_model.pth"
)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

model = models.efficientnet_b0(weights=None)

in_features = model.classifier[1].in_features

model.classifier = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(in_features, 2)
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

    return {
        "deepfake": float(probabilities[0]),
        "real": float(probabilities[1])
    }