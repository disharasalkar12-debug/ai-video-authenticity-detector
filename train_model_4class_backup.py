import torch
import torch.nn as nn
from torchvision import datasets
from torchvision import transforms
from torchvision import models
from torch.utils.data import DataLoader
from tqdm import tqdm

# =========================
# CONFIG
# =========================

BATCH_SIZE = 32
EPOCHS = 3          # Start with 3. Increase later.
LEARNING_RATE = 0.0001

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

print("=" * 50)
print("DEVICE:", DEVICE)
print("=" * 50)

# =========================
# TRANSFORMS
# =========================

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# =========================
# DATASETS
# =========================

print("Loading datasets...")

train_dataset = datasets.ImageFolder(
    "processed_dataset/train",
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    "processed_dataset/validation",
    transform=val_transform
)

print("Classes:", train_dataset.classes)
print("Train Images:", len(train_dataset))
print("Validation Images:", len(val_dataset))

# =========================
# DATALOADERS
# =========================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# =========================
# MODEL
# =========================

print("Loading EfficientNet-B0...")

model = models.efficientnet_b0(
    weights=models.EfficientNet_B0_Weights.DEFAULT
)

in_features = model.classifier[1].in_features

model.classifier = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(in_features, 4)
)

model = model.to(DEVICE)

print("Model Loaded")

# =========================
# LOSS
# =========================

class_weights = torch.tensor(
    [1.0, 100.0, 1.0, 100.0],
    dtype=torch.float32
).to(DEVICE)

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# =========================
# TRAINING
# =========================

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    loop = tqdm(train_loader)

    for images, labels in loop:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

        loop.set_description(
            f"Epoch [{epoch+1}/{EPOCHS}]"
        )

        loop.set_postfix(
            loss=loss.item()
        )

    train_acc = 100 * correct / total

    print(
        f"\nEpoch {epoch+1}/{EPOCHS}"
    )

    print(
        f"Train Loss: {running_loss:.4f}"
    )

    print(
        f"Train Accuracy: {train_acc:.2f}%"
    )

    # =====================
    # VALIDATION
    # =====================

    model.eval()

    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            _, predicted = torch.max(
                outputs,
                1
            )

            val_total += labels.size(0)

            val_correct += (
                predicted == labels
            ).sum().item()

    val_acc = 100 * val_correct / val_total

    print(
        f"Validation Accuracy: {val_acc:.2f}%"
    )

# =========================
# SAVE MODEL
# =========================

torch.save(
    model.state_dict(),
    "video_authenticity_model.pth"
)

print("\nTraining Complete")

print(
    "Model Saved -> video_authenticity_model.pth"
)