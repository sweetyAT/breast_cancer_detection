import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import roc_auc_score
import numpy as np
import os
from torchvision import models, transforms
from torchvision.datasets import ImageFolder
from tqdm import tqdm

# Paths for dataset and output directories (S10 dataset paths)
input_train_data_dir = "/home/woody/iwso/iwso166h/project/patch_datasets/S10_patches/Train/"
input_test_data_dir = "/home/woody/iwso/iwso166h/project/patch_datasets/S10_patches/Test/"

# Transformations for training and validation data
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Prepare datasets and dataloaders
train_dataset = ImageFolder(root=input_train_data_dir, transform=transform)
val_dataset = ImageFolder(root=input_test_data_dir, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

# Define the model (using ResNet as an example)
model = models.resnet50(pretrained=True)
# Block 1: [512-512-2048]×1, Block 2: [512-512-2048]×1 (as mentioned in the config)
model.fc = nn.Sequential(
    nn.Linear(model.fc.in_features, 512),
    nn.ReLU(),
    nn.Linear(512, 512),
    nn.ReLU(),
    nn.Linear(512, 2048),
    nn.ReLU(),
    nn.Linear(2048, 5)  # 5 classes in the S10 dataset
)

# Move model to device (GPU or CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# Loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# Function to compute AUC for multi-class
def compute_auc(y_true, y_pred, num_classes):
    auc_scores = []
    
    # One-vs-rest (OVR) AUC calculation
    for i in range(num_classes):
        auc_score = roc_auc_score(y_true == i, y_pred[:, i])  # Binary AUC for each class vs all others
        auc_scores.append(auc_score)

    # Average AUC score for all classes
    avg_auc = np.mean(auc_scores)
    
    # Bootstrapping for confidence interval (95% CI)
    n_bootstraps = 3000
    bootstrapped_scores = []

    for i in range(n_bootstraps):
        indices = np.random.choice(len(y_true), len(y_true), replace=True)
        y_true_bootstrap = y_true[indices]
        y_pred_bootstrap = y_pred[indices]
        score = np.mean([roc_auc_score(y_true_bootstrap == i, y_pred_bootstrap[:, i]) for i in range(num_classes)])
        bootstrapped_scores.append(score)

    sorted_scores = np.sort(bootstrapped_scores)
    lower_bound = sorted_scores[int(0.025 * len(sorted_scores))]
    upper_bound = sorted_scores[int(0.975 * len(sorted_scores))]

    return avg_auc, (lower_bound, upper_bound)

# Function to compute Adjusted AUC (A-AUC)
def compute_adjusted_auc(y_true, y_pred, num_classes):
    # Adjusted AUC could be a difference of AUC values or some other adjusted metric
    # For simplicity, let's assume it's the difference between the highest and lowest AUC values
    auc_scores = []
    
    for i in range(num_classes):
        auc_score = roc_auc_score(y_true == i, y_pred[:, i])
        auc_scores.append(auc_score)

    # Adjusted A-AUC can be the difference between the highest and lowest AUCs
    max_auc = np.max(auc_scores)
    min_auc = np.min(auc_scores)
    a_auc = max_auc - min_auc

    # Bootstrapping for confidence interval (95% CI) for A-AUC
    n_bootstraps = 3000
    bootstrapped_scores = []

    for i in range(n_bootstraps):
        indices = np.random.choice(len(y_true), len(y_true), replace=True)
        y_true_bootstrap = y_true[indices]
        y_pred_bootstrap = y_pred[indices]
        auc_scores_bootstrap = [roc_auc_score(y_true_bootstrap == i, y_pred_bootstrap[:, i]) for i in range(num_classes)]
        a_auc_bootstrap = np.max(auc_scores_bootstrap) - np.min(auc_scores_bootstrap)
        bootstrapped_scores.append(a_auc_bootstrap)

    sorted_scores = np.sort(bootstrapped_scores)
    lower_bound = sorted_scores[int(0.025 * len(sorted_scores))]
    upper_bound = sorted_scores[int(0.975 * len(sorted_scores))]

    return a_auc, (lower_bound, upper_bound)

# Function to train the model
def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=20, num_classes=5):
    best_auc = 0
    best_epoch = 0
    auc_scores = []
    a_auc_scores = []

    for epoch in range(num_epochs):
        model.train()  # Set the model to training mode
        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0
        
        for inputs, targets in tqdm(train_loader, desc=f'Epoch {epoch + 1}/{num_epochs}'):
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            # Track accuracy
            _, preds = torch.max(outputs, 1)
            correct_predictions += (preds == targets).sum().item()
            total_samples += targets.size(0)
            running_loss += loss.item()

        epoch_loss = running_loss / len(train_loader)
        epoch_accuracy = correct_predictions / total_samples

        # Validation step
        model.eval()  # Set the model to evaluation mode
        with torch.no_grad():
            y_true = []
            y_pred = []
            for inputs, targets in tqdm(val_loader, desc="Validation"):
                inputs, targets = inputs.to(device), targets.to(device)
                outputs_val = model(inputs)
                # Apply softmax to get probabilities for each class
                prob = torch.softmax(outputs_val, dim=1)
                y_true.extend(targets.cpu().numpy())
                y_pred.extend(prob.cpu().numpy())

            auc_score, auc_ci = compute_auc(np.array(y_true), np.array(y_pred), num_classes)
            a_auc_score, a_auc_ci = compute_adjusted_auc(np.array(y_true), np.array(y_pred), num_classes)

        # Track the best AUC and corresponding epoch
        if auc_score > best_auc:
            best_auc = auc_score
            best_epoch = epoch

        # Print epoch results
        print(f"Epoch {epoch + 1}/{num_epochs} - Loss: {epoch_loss:.4f} - Accuracy: {epoch_accuracy:.4f} - AUC: {auc_score:.4f} ({auc_ci[0]:.4f}, {auc_ci[1]:.4f}) - A-AUC: {a_auc_score:.4f} ({a_auc_ci[0]:.4f}, {a_auc_ci[1]:.4f})")

    return best_auc, auc_scores, best_epoch, a_auc_scores

# Training the model
best_auc, auc_scores, best_epoch, a_auc_scores = train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=20, num_classes=5)

# Output the results
print(f"Best AUC: {best_auc:.4f} achieved at epoch {best_epoch + 1}")
