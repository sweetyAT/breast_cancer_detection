import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms, models
from torchvision.models import ResNet50_Weights, VGG16_Weights
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

# Dataset paths
data_dir = "/home/hpc/iwso/iwso166h/extracted_data/S_1"
train_data_dir = os.path.join(data_dir, "Train")
val_data_dir = os.path.join(data_dir, "Test")

# Image dimensions and batch size
IMG_HEIGHT, IMG_WIDTH = 224, 224
BATCH_SIZE = 2  # Due to GPU memory limits

# Number of classes
NUM_CLASSES = 5

# Compute class weights to handle class imbalance
def get_class_weights(data_dir):
    class_names = os.listdir(data_dir)
    class_indices = []
    # Iterate through each class folder and collect the corresponding indices for each image
    for class_idx, class_name in enumerate(class_names):
        class_folder = os.path.join(data_dir, class_name)
        class_indices.extend([class_idx] * len(os.listdir(class_folder)))
    
    # Compute class weights
    class_weights = compute_class_weight(class_weight='balanced', classes=np.arange(NUM_CLASSES), y=np.array(class_indices))
    return torch.tensor(class_weights, dtype=torch.float)

class_weights = get_class_weights(train_data_dir)

# Data augmentation and preprocessing
transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(25),
    transforms.ColorJitter(brightness=0.2),
    transforms.RandomResizedCrop(IMG_HEIGHT),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

transform_val = transforms.Compose([
    transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
    transforms.CenterCrop(IMG_HEIGHT),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Load data
train_dataset = datasets.ImageFolder(train_data_dir, transform=transform_train)
val_dataset = datasets.ImageFolder(val_data_dir, transform=transform_val)

# Weighted sampling for class balancing
train_weights = [class_weights[class_idx] for class_idx in train_dataset.targets]
train_sampler = WeightedRandomSampler(train_weights, len(train_weights))

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=train_sampler)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# Function to build model
def build_model(base_model_type, num_classes):
    if base_model_type == "ResNet50":
        model = models.resnet50(weights=ResNet50_Weights.DEFAULT)
        for param in model.parameters():
            param.requires_grad = False
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif base_model_type == "VGG16":
        model = models.vgg16(weights=VGG16_Weights.DEFAULT)
        for param in model.parameters():
            param.requires_grad = False
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
    else:
        raise ValueError("Unsupported base model type.")
    return model

# Training function
def train_model(base_model_type, model_save_path):
    model = build_model(base_model_type, NUM_CLASSES)
    model = model.cuda()  # Move model to GPU if available
    
    # Optimizer and loss function
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss(weight=class_weights.cuda())  # Use class weights for balancing

    # Training phase 1: Fine-tune new top layers
    for param in model.parameters():
        param.requires_grad = False
    if base_model_type == "ResNet50":
        for param in model.fc.parameters():  # Unfreeze the final layer (ResNet50)
            param.requires_grad = True
        optimizer = optim.Adam(model.fc.parameters(), lr=1e-4, weight_decay=0.001)
    elif base_model_type == "VGG16":
        for param in model.classifier[6].parameters():  # Unfreeze the final classifier layer (VGG16)
            param.requires_grad = True
        optimizer = optim.Adam(model.classifier[6].parameters(), lr=1e-4, weight_decay=0.001)

    for epoch in range(30):  # First 30 epochs for phase 1
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for images, labels in train_loader:
            images, labels = images.cuda(), labels.cuda()
            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        print(f"Epoch [{epoch + 1}/30], Loss: {running_loss/len(train_loader)}, Accuracy: {100 * correct/total}%")

    # Phase 2: Unfreeze all layers and train for 20 epochs with a smaller learning rate
    for param in model.parameters():
        param.requires_grad = True
    
    optimizer = optim.Adam(model.parameters(), lr=1e-5, weight_decay=0.01)
    
    for epoch in range(20):  # Second 20 epochs for phase 2
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for images, labels in train_loader:
            images, labels = images.cuda(), labels.cuda()
            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        print(f"Epoch [{epoch + 1}/20], Loss: {running_loss/len(train_loader)}, Accuracy: {100 * correct/total}%")

    # Continue training VGG16 with 200 more epochs if the base model is VGG16
    if base_model_type == "VGG16":
        for epoch in range(200):  # Additional 200 epochs for VGG16
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            for images, labels in train_loader:
                images, labels = images.cuda(), labels.cuda()
                optimizer.zero_grad()

                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

            print(f"Epoch [{epoch + 1}/200], Loss: {running_loss/len(train_loader)}, Accuracy: {100 * correct/total}%")

    # Save the model
    torch.save(model.state_dict(), model_save_path)
    print(f"Model saved to {model_save_path}")

# Train models for ResNet50 and VGG16
print("Training ResNet50 on S1 dataset...")
train_model("ResNet50", "S1_patch_classifier_resnet.pth")

print("Training VGG16 on S1 dataset...")
train_model("VGG16", "S1_patch_classifier_vgg16.pth")
