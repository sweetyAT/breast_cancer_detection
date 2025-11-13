import torch
import torch.nn as nn
from torchvision import models, transforms
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score
import numpy as np
import os
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

# Define paths for models and datasets
resnet_model_path = '/home/woody/iwso/iwso166h/project/S10_patch_classifier_resnet.pth'
vgg16_model_path = '/home/woody/iwso/iwso166h/project/S10_patch_classifier_vgg16.pth'
test_data_path = '/home/woody/iwso/iwso166h/project/patch_datasets/S10_patches/Test'

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load the test dataset
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

test_dataset = ImageFolder(test_data_path, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# Load class names
class_names = test_dataset.classes  # e.g., ['BACKGROUND', 'calc_BENIGN', ...]

# Load ResNet50 model
resnet_model = models.resnet50()
resnet_model.fc = nn.Linear(resnet_model.fc.in_features, len(class_names))  # Adjust output layer
resnet_model.load_state_dict(torch.load(resnet_model_path, map_location=device))
resnet_model.to(device)
resnet_model.eval()

# Load VGG16 model
vgg16_model = models.vgg16()
vgg16_model.classifier[6] = nn.Linear(vgg16_model.classifier[6].in_features, len(class_names))  # Adjust output layer
vgg16_model.load_state_dict(torch.load(vgg16_model_path, map_location=device))
vgg16_model.to(device)
vgg16_model.eval()

def evaluate_model(model, model_name):
    """Evaluate the model and generate classification metrics."""
    y_true = []
    y_pred = []

    # Iterate through the test dataset
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())

    # Compute evaluation metrics
    accuracy = accuracy_score(y_true, y_pred) * 100
    precision = precision_score(y_true, y_pred, average='weighted') * 100
    recall = recall_score(y_true, y_pred, average='weighted') * 100
    f1 = f1_score(y_true, y_pred, average='weighted') * 100

    print(f"\nEvaluation Metrics for {model_name}:")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Precision: {precision:.2f}%")
    print(f"Recall: {recall:.2f}%")
    print(f"F1-Score: {f1:.2f}%")
    
    # Generate a classification report
    report = classification_report(y_true, y_pred, target_names=class_names)
    print(f"\nClassification Report for {model_name}:")
    print(report)

# Evaluate ResNet50
evaluate_model(resnet_model, "ResNet50")

# Evaluate VGG16
evaluate_model(vgg16_model, "VGG16")
