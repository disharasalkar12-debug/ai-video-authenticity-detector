# How to Connect a Real EfficientNet-B0 Model

Install PyTorch compatible with your Python version. On macOS, Python 3.11 is usually safer than Python 3.14 for ML libraries.

## Model Code Example

```python
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

class DeepfakeEfficientNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        in_features = self.model.classifier[1].in_features
        self.model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)
```

## Inference Replacement

Replace `predict_face()` inside `detector/ml_model/predictor.py` with:

```python
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'
MODEL = DeepfakeEfficientNet().to(DEVICE)
MODEL.load_state_dict(torch.load('detector/ml_model/weights/efficientnet_b0_deepfake.pth', map_location=DEVICE))
MODEL.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def predict_face(face_image_path):
    image = Image.open(face_image_path).convert('RGB')
    tensor = transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        return float(MODEL(tensor).item())
```
