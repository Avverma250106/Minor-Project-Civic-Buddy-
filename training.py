import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms, datasets, models

# ==============================
# CONFIG
# ==============================
dataset_path = "civil_complaints_dataset"
batch_size = 16
epochs = 15
learning_rate = 1e-4
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==============================
# DEFINE CLASS LISTS
# ==============================
branch1_classes = ["pothole_on_road", "open_manhole", "damaged_sidewalk", "construction_debris"]
branch2_classes = ["garbage_littering", "illegal_dumping", "overflowing_drain"]
branch3_classes = ["broken_streetlight", "water_leakage", "fallen_tree_on_road"]

# ==============================
# TRANSFORMS
# ==============================
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ==============================
# MODEL CREATION FUNCTION
# ==============================
def create_model(num_classes):
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model

# ==============================
# TRAINING FUNCTION
# ==============================
def train_branch(class_names, model_name):
    print(f"\n=== TRAINING {model_name} ===")

    # Create dataset from only relevant classes
    full_dataset = datasets.ImageFolder(dataset_path, transform=train_transform)
    class_indices = [full_dataset.class_to_idx[c] for c in class_names]
    filtered_dataset = [(img, label) for img, label in full_dataset if label in class_indices]

    # Remap labels to start at 0
    label_map = {old: new for new, old in enumerate(class_indices)}
    filtered_dataset = [(img, label_map[label]) for img, label in filtered_dataset]

    # Split dataset
    train_size = int(0.7 * len(filtered_dataset))
    val_size = int(0.15 * len(filtered_dataset))
    test_size = len(filtered_dataset) - train_size - val_size
    train_ds, val_ds, test_ds = random_split(filtered_dataset, [train_size, val_size, test_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    # Model, loss, optimizer
    model = create_model(len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    # Training loop
    for epoch in range(epochs):
        model.train()
        running_loss = 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        avg_train_loss = running_loss / len(train_loader)

        # Validation
        model.eval()
        val_loss = 0
        correct = 0
        total = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        avg_val_loss = val_loss / len(val_loader)
        val_acc = 100 * correct / total
        scheduler.step(avg_val_loss)

        print(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.2f}%")

    # Testing
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    test_acc = 100 * correct / total
    print(f"📊 Test Accuracy for {model_name}: {test_acc:.2f}%")

    # Save model
    torch.save(model.state_dict(), f"{model_name}.pth")
    return model

# ==============================
# MAIN ENTRY POINT (Windows Fix)
# ==============================
if __name__ == "__main__":
    torch.multiprocessing.freeze_support()

    branch1_model = train_branch(branch1_classes, "branch1_model")
    branch2_model = train_branch(branch2_classes, "branch2_model")
    branch3_model = train_branch(branch3_classes, "branch3_model")
