import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

# Paths for dataset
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

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

# Define the model class
class HeatmapResNet(nn.Module):
    def __init__(self):
        super(HeatmapResNet, self).__init__()
        self.patch_classifier = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.fc_layers = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 5)  # Assuming 5 output classes
        )

    def forward(self, x):
        patch_features = self.patch_classifier(x)
        x = torch.flatten(patch_features, 1)
        x = self.fc_layers(x)
        return x

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = HeatmapResNet().to(device)

# Define loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Load checkpoint if available
checkpoint_path = "S10_41_epoch_40.pth"
start_epoch = 1  # Default to start from scratch

if os.path.exists(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1  # Resume from next epoch
        print(f"Resumed training from {checkpoint_path}, starting at epoch {start_epoch}")
    else:
        model.load_state_dict(checkpoint)
        print(f"Checkpoint found but optimizer state missing. Loaded model weights only.")

else:
    print("No checkpoint found. Training from scratch.")

# Training loop
num_epochs = 10  # Continue training for 10 more epochs

for epoch in range(start_epoch, start_epoch + num_epochs):
    model.train()
    running_loss = 0.0
    
    for inputs, targets in tqdm(train_loader, desc=f"Training Epoch {epoch}"):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    
    avg_loss = running_loss / len(train_loader)
    print(f"Epoch {epoch}: Loss = {avg_loss:.4f}")

    # Save checkpoint
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict()
    }, f"S10_continued_epoch_{epoch}.pth")

# Function to compute AUC with bootstrapping
def compute_auc_with_ci(y_true, y_pred, num_classes, n_bootstraps=3000):
    auc_scores, lower_bounds, upper_bounds = [], [], []
    np.random.seed(42)

    for i in range(num_classes):
        class_true = (y_true == i).astype(int)
        class_pred = y_pred[:, i]

        auc_score = roc_auc_score(class_true, class_pred)
        auc_scores.append(auc_score)

        # Bootstrapping for confidence intervals
        bootstrapped_scores = []
        for _ in range(n_bootstraps):
            indices = np.random.randint(0, len(class_true), len(class_true))
            if len(np.unique(class_true[indices])) < 2:
                continue
            score = roc_auc_score(class_true[indices], class_pred[indices])
            bootstrapped_scores.append(score)

        sorted_scores = np.sort(bootstrapped_scores)
        lower_bounds.append(sorted_scores[int(0.025 * len(sorted_scores))])
        upper_bounds.append(sorted_scores[int(0.975 * len(sorted_scores))])

    return auc_scores, lower_bounds, upper_bounds

# Evaluate AUC with CI
model.eval()
y_true, y_pred = [], []

with torch.no_grad():
    for inputs, targets in tqdm(val_loader, desc="Evaluating Model"):
        inputs, targets = inputs.to(device), targets.to(device)
        outputs_val = model(inputs)
        prob = torch.softmax(outputs_val, dim=1)
        y_true.extend(targets.cpu().numpy())
        y_pred.extend(prob.cpu().numpy())

y_true = np.array(y_true)
y_pred = np.array(y_pred)
auc_scores, lower_bounds, upper_bounds = compute_auc_with_ci(y_true, y_pred, num_classes=5)

# Compute overall AUC
overall_auc = np.mean(auc_scores)
overall_lower_bound = np.mean(lower_bounds)
overall_upper_bound = np.mean(upper_bounds)

# Display AUC results
print("\n=== AUC Confidence Intervals (Per Class) ===")
for i, (auc, lower, upper) in enumerate(zip(auc_scores, lower_bounds, upper_bounds)):
    print(f"Class {i}: AUC = {auc:.4f}, CI = [{lower:.4f}, {upper:.4f}]")

print("\n=== Overall AUC ===")
print(f"Overall AUC: {overall_auc:.4f}, CI = [{overall_lower_bound:.4f}, {overall_upper_bound:.4f}]")

# Function to generate feature map heatmap
def generate_heatmap(model, dataloader, save_path):
    model.eval()
    feature_maps = []
    with torch.no_grad():
        for inputs, _ in dataloader:
            inputs = inputs.to(device)
            features = model.patch_classifier(inputs).cpu().numpy()
            feature_maps.append(features)
            break  # Only visualize one batch

    feature_maps = np.array(feature_maps).squeeze()
    avg_feature_map = np.mean(feature_maps, axis=0).squeeze()

    plt.figure(figsize=(10, 8))
    sns.heatmap(avg_feature_map, cmap='viridis')
    plt.title("Feature Map Heatmap")
    plt.savefig(save_path)
    plt.close()
    print(f"Heatmap saved as {save_path}")

# Save heatmap
heatmap_path = "S10_41Heatmap.png"
generate_heatmap(model, val_loader, heatmap_path)
