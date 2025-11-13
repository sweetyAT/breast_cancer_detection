import os
import torch
import torchvision
from torchvision import models, transforms
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch import nn, optim
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

# Define paths for models and datasets
resnet_model_path = '/home/woody/iwso/iwso166h/project/S10_patch_classifier_resnet.pth'
vgg16_model_path = '/home/woody/iwso/iwso166h/project/S10_patch_classifier_vgg16.pth'
train_data_path = '/home/woody/iwso/iwso166h/project/patch_datasets/S10_patches/Train'
test_data_path = '/home/woody/iwso/iwso166h/project/patch_datasets/S10_patches/Test'

# Device setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Class labels
class_names = ["BACKGROUND", "calc_BENIGN", "calc_MALIGNANT", "mass_BENIGN", "mass_MALIGNANT"]

# Step 1: Define data transformations
train_transforms = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
])

test_transforms = transforms.Compose([
    transforms.ToTensor(),
])

# Step 2: Create datasets
train_dataset = torchvision.datasets.ImageFolder(root=train_data_path, transform=train_transforms)
test_dataset = torchvision.datasets.ImageFolder(root=test_data_path, transform=test_transforms)

# Step 3: Calculate class weights for training
class_counts = [train_dataset.targets.count(i) for i in range(len(class_names))]
total_samples = sum(class_counts)
class_weights = torch.tensor([total_samples / (len(class_counts) * count) for count in class_counts], dtype=torch.float32)

# Step 4: Define WeightedRandomSampler for balanced sampling
sample_weights = [class_weights[label] for label in train_dataset.targets]
sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

# Step 5: Create DataLoaders
train_loader = DataLoader(train_dataset, batch_size=32, sampler=sampler)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# Step 6: Load models
resnet50 = models.resnet50(pretrained=True)
resnet50.fc = nn.Linear(resnet50.fc.in_features, len(class_names))
resnet50 = resnet50.to(device)

vgg16 = models.vgg16(pretrained=True)
vgg16.classifier[6] = nn.Linear(vgg16.classifier[6].in_features, len(class_names))
vgg16 = vgg16.to(device)

# Step 7: Define loss function and optimizer
loss_fn = nn.CrossEntropyLoss(weight=class_weights.to(device))
optimizer_resnet = optim.Adam(resnet50.parameters(), lr=1e-4)
optimizer_vgg = optim.Adam(vgg16.parameters(), lr=1e-4)

# Step 8: Train models
num_epochs = 10

for epoch in range(num_epochs):
    resnet50.train()
    vgg16.train()
    
    running_loss_resnet = 0.0
    running_loss_vgg = 0.0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        # Train ResNet50
        optimizer_resnet.zero_grad()
        outputs_resnet = resnet50(images)
        loss_resnet = loss_fn(outputs_resnet, labels)
        loss_resnet.backward()
        optimizer_resnet.step()
        running_loss_resnet += loss_resnet.item()

        # Train VGG16
        optimizer_vgg.zero_grad()
        outputs_vgg = vgg16(images)
        loss_vgg = loss_fn(outputs_vgg, labels)
        loss_vgg.backward()
        optimizer_vgg.step()
        running_loss_vgg += loss_vgg.item()
    
    print(f"Epoch [{epoch + 1}/{num_epochs}], ResNet50 Loss: {running_loss_resnet:.4f}, VGG16 Loss: {running_loss_vgg:.4f}")

# Save models
torch.save(resnet50.state_dict(), resnet_model_path)
torch.save(vgg16.state_dict(), vgg16_model_path)
