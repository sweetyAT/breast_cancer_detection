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

# Dataset paths
input_train_data_dir = "/home/woody/iwso/iwso166h/project/patch_datasets/S10_patches/Train/"
input_test_data_dir = "/home/woody/iwso/iwso166h/project/patch_datasets/S10_patches/Test/"

# Transformations
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Load datasets and DataLoaders
train_dataset = ImageFolder(root=input_train_data_dir, transform=transform)
val_dataset = ImageFolder(root=input_test_data_dir, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

# Define the model
class CustomResNet50(nn.Module):
    def __init__(self, num_classes=5):
        super(CustomResNet50, self).__init__()
        self.base_model = models.resnet50(weights="IMAGENET1K_V1")
        self.fc = nn.Sequential(
            nn.Linear(self.base_model.fc.in_features, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, num_classes)
        )
        self.base_model.fc = self.fc

    def forward(self, x):
        return self.base_model(x)

# Initialize model
model = CustomResNet50(num_classes=5)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# Loss function & optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# Set checkpoint file to resume training
checkpoint_path = "S10_34_epoch_33.pth"

# Load checkpoint function
def load_checkpoint(model, optimizer, checkpoint_path):
    if os.path.exists(checkpoint_path):
        print(f"Loading checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)

        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # Ensure optimizer parameters are on correct device
        for param_group in optimizer.param_groups:
            param_group['params'] = [p.to(device) for p in param_group['params']]
        
        epoch = checkpoint['epoch'] + 1  # Resume from next epoch (34)
        auc_score = checkpoint['auc_score']

        print(f"Resumed from checkpoint {checkpoint_path}: Starting at Epoch {epoch}")
        return model, optimizer, epoch, auc_score
    else:
        print("Checkpoint file not found. Starting from scratch.")
        return model, optimizer, 0, 0.0

# Load checkpoint
start_epoch = 0
auc_score = 0.0

if os.path.exists(checkpoint_path):
    model, optimizer, start_epoch, auc_score = load_checkpoint(model, optimizer, checkpoint_path)
else:
    print("Checkpoint not found. Training from scratch.")

def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=50):
    for epoch in range(start_epoch, num_epochs):
        print(f"Starting training for Epoch {epoch}/{num_epochs-1}")
        
        model.train()
        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0

        for inputs, targets in tqdm(train_loader, desc=f'Epoch {epoch}/{num_epochs-1}'):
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

        # Validation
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

        # Compute AUC scores
        auc_scores = [roc_auc_score(np.array(y_true) == i, np.array(y_pred)[:, i]) for i in range(5)]
        avg_auc = np.mean(auc_scores)

        # Compute min, max, and mean AUC
        min_auc, max_auc = min(auc_scores), max(auc_scores)
        mean_auc = np.mean(auc_scores)

        # Print formatted output
        print(f"Epoch {epoch}: Loss: {epoch_loss:.4f}, Accuracy: {epoch_accuracy:.4f}, "
              f"AUC: {mean_auc:.4f} [{min_auc:.4f}, {max_auc:.4f}]  "
              f"A-AUC: {avg_auc:.4f} [{min_auc:.4f}, {max_auc:.4f}]")

        # Save checkpoint
        checkpoint_filename = f"S10_34_epoch_{epoch}.pth"
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'auc_score': avg_auc,
        }, checkpoint_filename)
        print(f"Checkpoint saved: {checkpoint_filename}")

# Start training from last checkpointed epoch (Epoch 34)
train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=35)
