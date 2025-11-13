import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms, models
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
from torchvision.models import ResNet50_Weights, VGG16_Weights

# Dataset paths for S10 patch dataset
data_dir = "/home/hpc/iwso/iwso166h/extracted_data/S_10"
train_data_dir = os.path.join(data_dir, "Train")
val_data_dir = os.path.join(data_dir, "Test")

# Image dimensions and batch size
IMG_HEIGHT, IMG_WIDTH = 224, 224
BATCH_SIZE = 32  # Increased for S10 dataset

# Number of classes
NUM_CLASSES = 5

# Compute class weights to handle class imbalance
def get_class_weights(data_dir):
    class_names = os.listdir(data_dir)
    class_counts = [len(os.listdir(os.path.join(data_dir, class_name))) for class_name in class_names]
    total_counts = sum(class_counts)
    class_weights = [total_counts / (len(class_names) * count) for count in class_counts]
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
        model = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)  # Updated to use weights
        for param in model.parameters():
            param.requires_grad = False
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif base_model_type == "VGG16":
        model = models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1)  # Updated to use weights
        for param in model.parameters():
            param.requires_grad = False
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)  # Replace final classifier layer
    else:
        raise ValueError("Unsupported base model type.")
    return model

# Training function
def train_model(base_model_type, model_save_path):
    model = build_model(base_model_type, NUM_CLASSES)
    model = model.cuda()  # Move model to GPU if available
    
    # Optimizer and loss function
    criterion = nn.CrossEntropyLoss(weight=class_weights.cuda())  # Use class weights for balancing
    
    # Phase 1: Fine-tune new top layers
    for param in model.parameters():
        param.requires_grad = False
    if base_model_type == "ResNet50":
        for param in model.fc.parameters():  # ResNet specific
            param.requires_grad = True
        optimizer = optim.Adam(model.fc.parameters(), lr=1e-4, weight_decay=0.001)
    elif base_model_type == "VGG16":
        for param in model.classifier[6].parameters():  # Final layer of VGG classifier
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

        print(f"Epoch [{epoch + 1}/30], Loss: {running_loss/len(train_loader):.4f}, Accuracy: {100 * correct/total:.2f}%")

    # Phase 2: Unfreeze all layers and train with a smaller learning rate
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

        print(f"Epoch [{epoch + 1}/20], Loss: {running_loss/len(train_loader):.4f}, Accuracy: {100 * correct/total:.2f}%")

    # Save the model
    torch.save(model.state_dict(), model_save_path)
    print(f"Model saved to {model_save_path}")

# Train models for ResNet50 and VGG16 on S10 dataset
print("Training ResNet50 on S10 dataset...")
train_model("ResNet50", "S10_patch_classifier_resnet.pth")

print("Training VGG16 on S10 dataset...")
train_model("VGG16", "S10_patch_classifier_vgg16.pth")
