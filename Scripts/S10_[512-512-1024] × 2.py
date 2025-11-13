import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
from sklearn.metrics import roc_auc_score
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

# Paths for dataset and output directories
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

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)  
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

# Define the model with heatmap generation
class HeatmapFCResNet(nn.Module):
    def __init__(self):
        super(HeatmapFCResNet, self).__init__()
        self.pool = nn.Conv2d(3, 64, kernel_size=5, stride=1, padding=2)
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))  
        self.fc1 = nn.Linear(64, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 5)
        self.last_feature_maps = None  # Store the last feature maps for heatmap

    def forward(self, x):
        x = self.pool(x)
        self.last_feature_maps = x.detach().cpu().numpy()  # Store feature maps
        x = self.global_avg_pool(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)
        return x

# Function to compute AUC and its 95% confidence interval
def compute_auc_with_ci(y_true, y_pred, num_classes, n_bootstraps=3000):
    auc_scores = []
    bootstrapped_scores = []

    for i in range(num_classes):
        auc_score = roc_auc_score(y_true == i, y_pred[:, i])
        auc_scores.append(auc_score)

    for _ in range(n_bootstraps):
        indices = np.random.choice(len(y_true), len(y_true), replace=True)
        y_true_bootstrap = y_true[indices]
        y_pred_bootstrap = y_pred[indices]
        bootstrap_auc_scores = [roc_auc_score(y_true_bootstrap == i, y_pred_bootstrap[:, i]) for i in range(num_classes)]
        bootstrapped_scores.append(np.mean(bootstrap_auc_scores))

    sorted_scores = np.sort(bootstrapped_scores)
    lower_bound = sorted_scores[int(0.025 * len(sorted_scores))]
    upper_bound = sorted_scores[int(0.975 * len(sorted_scores))]

    avg_auc = np.mean(auc_scores)
    return avg_auc, (lower_bound, upper_bound)

# Function to save checkpoint
def save_checkpoint(model, optimizer, epoch, auc_score):
    filename = f"S10_47_epoch{epoch + 1}.pth"
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'auc_score': auc_score,
    }, filename)
    print(f"Checkpoint saved: {filename}")

# Function to load checkpoint
def load_checkpoint(model, optimizer):
    checkpoints = [f for f in os.listdir() if f.startswith("S10_47_epoch") and f.endswith(".pth")]
    if checkpoints:
        checkpoints.sort(key=os.path.getctime)  # Load the latest checkpoint
        latest_checkpoint = checkpoints[-1]
        checkpoint = torch.load(latest_checkpoint)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        epoch = checkpoint["epoch"]
        auc_score = checkpoint["auc_score"]
        print(f"Resuming from {latest_checkpoint}: Epoch {epoch + 1}, AUC {auc_score:.4f}")
        return model, optimizer, epoch + 1, auc_score
    else:
        print("No checkpoint found. Starting from scratch.")
        return model, optimizer, 0, 0.0

# Train the model
def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=47):
    # Resume training if a checkpoint exists
    model, optimizer, start_epoch, _ = load_checkpoint(model, optimizer)

    for epoch in range(start_epoch, num_epochs):
        model.train()
        for inputs, targets in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}"):
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

        # Validation
        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs_val = model(inputs)
                prob = torch.softmax(outputs_val, dim=1)
                y_true.extend(targets.cpu().numpy())
                y_pred.extend(prob.cpu().numpy())

            auc_score, auc_ci = compute_auc_with_ci(np.array(y_true), np.array(y_pred), num_classes=5)

        print(f"Epoch {epoch + 1}/{num_epochs} - AUC: {auc_score:.4f} [{auc_ci[0]:.4f}, {auc_ci[1]:.4f}]")

        # Save checkpoint after each epoch
        save_checkpoint(model, optimizer, epoch + 1, auc_score)

    # Generate heatmap at the end of training
    if model.last_feature_maps is not None:
        final_heatmap_avg = np.mean(model.last_feature_maps[0], axis=0)
        plt.figure(figsize=(10, 8))
        sns.heatmap(final_heatmap_avg, cmap="viridis")
        plt.title("Final Heatmap After Training")
        plt.savefig("final_heatmap.png")
        plt.close()
        print("Final heatmap saved as final_heatmap.png")

# Initialize model and move to device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = HeatmapFCResNet().to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# Train the model
train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=47)
