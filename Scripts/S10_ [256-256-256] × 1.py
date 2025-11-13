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

# Define device (CUDA or CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Paths for dataset and output directories
input_train_data_dir = "/home/woody/iwso/iwso166h/project/patch_datasets/S10_patches/Train/"
input_test_data_dir = "/home/woody/iwso/iwso166h/project/patch_datasets/S10_patches/Test/"

# Data transformations for training and validation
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

# Define the model (ResNet50 with modified architecture for S10)
model = models.resnet50(pretrained=True)

# Modify the model architecture for S10
model.fc = nn.Sequential(
    nn.Linear(model.fc.in_features, 256),
    nn.ReLU(),
    nn.Linear(256, 256),
    nn.ReLU(),
    nn.Linear(256, 256),
    nn.ReLU(),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Linear(128, 128),
    nn.ReLU(),
    nn.Linear(128, 128),
    nn.ReLU(),
    nn.Linear(128, 5)  # Assuming there are 5 classes in your dataset
)

# Move model to device (GPU or CPU)
model = model.to(device)

# Loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# Function to save the model and optimizer state_dict
def save_checkpoint(model, optimizer, epoch, loss, checkpoint_dir):
    checkpoint_filename = f"S10_25_epoch{epoch + 1}.pth"
    checkpoint_path = os.path.join(checkpoint_dir, checkpoint_filename)
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }
    torch.save(checkpoint, checkpoint_path)
    print(f"Checkpoint saved to {checkpoint_path}")

# Function to compute A-AUC (average AUC with CI)
def compute_auc_and_aauc(y_true, y_pred, num_classes, n_bootstrap=3000):
    auc_scores = []
    for i in range(num_classes):
        auc_score = roc_auc_score(y_true == i, y_pred[:, i])
        auc_scores.append(auc_score)
    
    avg_auc = np.mean(auc_scores)
    
    # Bootstrapping for A-AUC
    bootstrapped_aucs = []
    for _ in range(n_bootstrap):
        indices = np.random.choice(len(y_true), len(y_true), replace=True)
        y_true_bootstrap = y_true[indices]
        y_pred_bootstrap = y_pred[indices]
        auc_scores_bootstrap = [roc_auc_score(y_true_bootstrap == i, y_pred_bootstrap[:, i]) for i in range(num_classes)]
        bootstrapped_aucs.append(np.mean(auc_scores_bootstrap))
    
    aauc = np.mean(bootstrapped_aucs)
    
    # Calculate the 95% CI for AUC and A-AUC
    sorted_aucs = np.sort(bootstrapped_aucs)
    auc_ci_lower = sorted_aucs[int(0.025 * len(sorted_aucs))]
    auc_ci_upper = sorted_aucs[int(0.975 * len(sorted_aucs))]
    
    return avg_auc, (auc_ci_lower, auc_ci_upper), aauc, (sorted_aucs[int(0.025 * len(sorted_aucs))], sorted_aucs[int(0.975 * len(sorted_aucs))])

# Load checkpoint if available
checkpoint_dir = './'  # Save checkpoints in the current working directory

start_epoch = 0  # Default start epoch if no checkpoint is found
checkpoint_path = os.path.join(checkpoint_dir, 'S10_25_epoch1.pth')
if os.path.exists(checkpoint_path):
    print(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    print(f"Resuming from epoch {start_epoch}")
else:
    print("No checkpoint found, starting training from scratch.")

# Function to train the model
def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=25, num_classes=5, start_epoch=0):
    best_aauc = 0
    best_epoch = 0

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

            # Track accuracy
            _, preds = torch.max(outputs, 1)
            correct_predictions += (preds == targets).sum().item()
            total_samples += targets.size(0)
            running_loss += loss.item()

        epoch_loss = running_loss / len(train_loader)
        epoch_accuracy = correct_predictions / total_samples

        # Save checkpoint at the end of each epoch
        save_checkpoint(model, optimizer, epoch, epoch_loss, checkpoint_dir)

        # Validation step
        model.eval()
        with torch.no_grad():
            y_true = []
            y_pred = []
            for inputs, targets in tqdm(val_loader, desc="Validation"):
                inputs, targets = inputs.to(device), targets.to(device)
                outputs_val = model(inputs)
                prob = torch.softmax(outputs_val, dim=1)
                y_true.extend(targets.cpu().numpy())
                y_pred.extend(prob.cpu().numpy())

            auc_score, auc_ci, aauc_score, aauc_ci = compute_auc_and_aauc(np.array(y_true), np.array(y_pred), num_classes)

        # Track the best A-AUC and corresponding epoch
        if aauc_score > best_aauc:
            best_aauc = aauc_score
            best_epoch = epoch

        # Print results
        print(f"Epoch {epoch + 1}/{num_epochs} - Loss: {epoch_loss:.4f} - Accuracy: {epoch_accuracy:.4f} - "
              f"AUC: {auc_score:.4f} ({auc_ci[0]:.4f}, {auc_ci[1]:.4f}) - "
              f"A-AUC: {aauc_score:.4f} ({aauc_ci[0]:.4f}, {aauc_ci[1]:.4f})")

    return best_aauc, best_epoch

# Train the model
best_aauc, best_epoch = train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=25, num_classes=5, start_epoch=start_epoch)

# Output the best A-AUC achieved and corresponding epoch
print(f"Best A-AUC: {best_aauc:.4f} achieved at epoch {best_epoch + 1}")
