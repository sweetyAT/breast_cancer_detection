import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
from sklearn.metrics import roc_auc_score
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

# Paths for dataset directories
input_train_data_dir = "/home/woody/iwso/iwso166h/project/patch_datasets/S10_patches/Train/"
input_test_data_dir = "/home/woody/iwso/iwso166h/project/patch_datasets/S10_patches/Test/"

# Transformations for input data
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Load datasets
train_dataset = ImageFolder(root=input_train_data_dir, transform=transform)
val_dataset = ImageFolder(root=input_test_data_dir, transform=transform)

# Batch size
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

# Define the model with a 2×2 pooling layer and fully connected layers
class HeatmapFC(nn.Module):
    def __init__(self):
        super(HeatmapFC, self).__init__()
        self.pool = nn.Conv2d(3, 64, kernel_size=5, stride=1, padding=2)  # Initial convolution
        self.avg_pool = nn.AdaptiveAvgPool2d((2, 2))  # Adaptive pooling to 2×2
        self.fc1 = nn.Linear(64 * 2 * 2, 512)  # Fully connected layer 1
        self.fc2 = nn.Linear(512, 256)        # Fully connected layer 2
        self.fc3 = nn.Linear(256, 5)          # Output layer for 5 classes

    def forward(self, x):
        x = self.pool(x)
        x = self.avg_pool(x)  # Reduce dimensions to 2x2
        x = torch.flatten(x, 1)  # Flatten for fully connected layers
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)
        return x

    # Function to generate and save heatmap after training
    def save_heatmap(self, sample_input, filename="FCL2_heatmap.png"):
        with torch.no_grad():
            x = self.pool(sample_input)
            heatmap = x.cpu().numpy()
            heatmap_avg = np.mean(heatmap[0], axis=0)  # Average across channels

            # Save the heatmap
            plt.figure(figsize=(10, 8))
            sns.heatmap(heatmap_avg, cmap="viridis")
            plt.title("Heatmap after Pooling Layer")
            plt.savefig(filename)
            print(f"Heatmap saved as {filename}")
            plt.close()

# Function to compute AUC with bootstrapping
def compute_auc_with_bootstrapping(y_true, y_pred, num_classes, n_bootstraps=3000):
    auc_scores = []
    for i in range(num_classes):
        auc_score = roc_auc_score(y_true == i, y_pred[:, i])
        auc_scores.append(auc_score)

    # Perform bootstrapping to estimate AUC confidence intervals
    bootstrap_aucs = []
    for _ in range(n_bootstraps):
        indices = np.random.choice(len(auc_scores), len(auc_scores), replace=True)  # Use the length of auc_scores
        bootstrap_aucs.append(np.mean([auc_scores[i] for i in indices]))

    # Calculate upper and lower bounds for the confidence interval
    lower_bound = np.percentile(bootstrap_aucs, 2.5)
    upper_bound = np.percentile(bootstrap_aucs, 97.5)

    avg_auc = np.mean(auc_scores)
    return avg_auc, lower_bound, upper_bound


# Function to save checkpoints
def save_checkpoint(model, optimizer, epoch, auc_score, filename="checkpoint_s10.pth"):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'auc_score': auc_score,
    }, filename)
    print(f"Checkpoint saved at epoch {epoch}")

# Function to load checkpoints
def load_checkpoint(model, optimizer, filename="checkpoint_s10.pth"):
    checkpoint = torch.load(filename)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    auc_score = checkpoint['auc_score']
    print(f"Resuming from epoch {epoch} with AUC {auc_score}")
    return model, optimizer, epoch, auc_score

# Training the model with bootstrapping for AUC calculation
def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=47, checkpoint_path="checkpoint_s10.pth"):
    start_epoch = 0

    # Check if checkpoint exists
    if os.path.exists(checkpoint_path):
        print(f"Checkpoint found at {checkpoint_path}. Loading...")
        model, optimizer, start_epoch, _ = load_checkpoint(model, optimizer, checkpoint_path)
    else:
        print(f"No checkpoint found at {checkpoint_path}. Starting from scratch.")

    for epoch in range(start_epoch, num_epochs):
        model.train()
        for inputs, targets in tqdm(train_loader, desc=f'Epoch {epoch + 1}/{num_epochs}'):
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

        # Validation step with bootstrapping for AUC calculation
        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for inputs, targets in tqdm(val_loader, desc="Validation"):
                inputs, targets = inputs.to(device), targets.to(device)
                outputs_val = model(inputs)
                prob = torch.softmax(outputs_val, dim=1)
                y_true.extend(targets.cpu().numpy())
                y_pred.extend(prob.cpu().numpy())

            auc_score, lower_bound, upper_bound = compute_auc_with_bootstrapping(np.array(y_true), np.array(y_pred), num_classes=5)
        print(f"Epoch {epoch + 1}/{num_epochs} - AUC: {auc_score:.4f} (95% CI: {lower_bound:.4f}, {upper_bound:.4f})")

        # Save checkpoint after each epoch
        save_checkpoint(model, optimizer, epoch + 1, auc_score, filename=checkpoint_path)

    # Save the heatmap at the end of training
    print("Saving heatmap after training...")
    sample_input, _ = next(iter(train_loader))  # Take a sample batch from the training data
    sample_input = sample_input.to(device)
    model.save_heatmap(sample_input, filename="FCL2_heatmap.png")

# Instantiate model and move to device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = HeatmapFC().to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# Train the model
train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=47)
