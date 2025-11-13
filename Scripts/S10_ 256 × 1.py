import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
import numpy as np
from torchvision import models, transforms
from torchvision.datasets import ImageFolder
from tqdm import tqdm
import os

# Paths for dataset and data loading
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

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

# Define the model
class CustomResNet50(nn.Module):
    def __init__(self, num_classes=5):
        super(CustomResNet50, self).__init__()
        self.base_model = models.resnet50(weights="IMAGENET1K_V1")
        
        # Block 1: 256x1
        self.fc_block1 = nn.Sequential(
            nn.Linear(self.base_model.fc.in_features, 256),
            nn.ReLU(),
        )
        
        # Block 2: 128x1
        self.fc_block2 = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

        self.base_model.fc = nn.Identity()  # Remove the original final layer

    def forward(self, x):
        x = self.base_model(x)  # Extract features from ResNet50
        x = self.fc_block1(x)   # Pass through Block 1
        x = self.fc_block2(x)   # Pass through Block 2
        return x

model = CustomResNet50(num_classes=5)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# Loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# Function to compute AUC and confidence intervals for multi-class
def compute_auc_with_ci(y_true, y_pred, num_classes, num_bootstrap=3000):
    auc_scores = []
    for i in range(num_classes):
        auc_score = roc_auc_score(y_true == i, y_pred[:, i])
        auc_scores.append(auc_score)
    avg_auc = np.mean(auc_scores)
    
    # Bootstrap to calculate the confidence intervals
    bootstrap_aucs = []
    rng = np.random.default_rng()
    for _ in range(num_bootstrap):
        indices = rng.integers(0, len(y_true), len(y_true))
        y_true_sample = y_true[indices]
        y_pred_sample = y_pred[indices, :]
        auc_sample = np.mean([roc_auc_score(y_true_sample == i, y_pred_sample[:, i]) for i in range(num_classes)])
        bootstrap_aucs.append(auc_sample)
    
    lower_bound = np.percentile(bootstrap_aucs, 2.5)
    upper_bound = np.percentile(bootstrap_aucs, 97.5)
    return avg_auc, (lower_bound, upper_bound)

# Function to compute A-AUC (Average AUC over epochs)
def compute_aa_auc(auc_scores):
    return np.mean(auc_scores)

# Function to save checkpoints with a custom name
def save_checkpoint(model, optimizer, epoch, auc_score, filename="S10_36_epochnum.pth"):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'auc_score': auc_score,
    }, filename)
    print(f"Checkpoint saved at epoch {epoch} with filename {filename}")

# Function to load checkpoints
def load_checkpoint(model, optimizer, filename="S10_36_epochnum.pth"):
    if os.path.exists(filename):
        checkpoint = torch.load(filename)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        epoch = checkpoint['epoch']
        auc_score = checkpoint['auc_score']
        print(f"Checkpoint found at {filename}. Resuming from epoch {epoch} with AUC {auc_score:.4f}")
        return model, optimizer, epoch, auc_score
    else:
        print(f"No checkpoint found at {filename}. Starting from scratch.")
        return model, optimizer, 0, 0.0

# Train the model
def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=36, checkpoint_path="S10_36_epochnum.pth"):
    start_epoch = 0
    auc_scores = []  # To store AUC values for A-AUC calculation
    if os.path.exists(checkpoint_path):
        print(f"Checkpoint found at {checkpoint_path}. Loading...")
        model, optimizer, start_epoch, _ = load_checkpoint(model, optimizer, checkpoint_path)
    else:
        print(f"No checkpoint found at {checkpoint_path}. Starting from scratch.")

    for epoch in range(start_epoch, num_epochs):
        model.train()
        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0

        for inputs, targets in tqdm(train_loader, desc=f'Epoch {epoch + 1}/{num_epochs}'):
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            _, preds = torch.max(outputs, 1)
            correct_predictions += (preds == targets).sum().item()
            total_samples += targets.size(0)
            running_loss += loss.item()

        epoch_loss = running_loss / len(train_loader)
        epoch_accuracy = correct_predictions / total_samples

        # Validation step
        model.eval()
        y_true = []
        y_pred = []
        with torch.no_grad():
            for inputs, targets in tqdm(val_loader, desc="Validation"):
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                prob = torch.softmax(outputs, dim=1)
                y_true.extend(targets.cpu().numpy())
                y_pred.extend(prob.cpu().numpy())

        auc_score, auc_ci = compute_auc_with_ci(np.array(y_true), np.array(y_pred), num_classes=5)
        auc_scores.append(auc_score)
        aa_auc = compute_aa_auc(auc_scores)
        
        print(f"Epoch {epoch + 1}: AUC: {auc_score:.4f} [{auc_ci[0]:.4f}, {auc_ci[1]:.4f}]  A-AUC: {aa_auc:.4f} [{auc_ci[0]:.4f}, {auc_ci[1]:.4f}]")

        # Save checkpoint
        save_checkpoint(model, optimizer, epoch, auc_score, filename=checkpoint_path)

# Start training
train_model(model, train_loader, val_loader, criterion, optimizer)
