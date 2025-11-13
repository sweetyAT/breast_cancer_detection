# Import required libraries
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.cuda.amp import autocast

# Define the model (same as during training)
class HeatmapFCResNet(nn.Module):
    def __init__(self):
        super(HeatmapFCResNet, self).__init__()
        self.conv1x1 = nn.Conv2d(3, 2048, kernel_size=1, stride=1)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(2048, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, 5)

    def forward(self, x):
        x = self.conv1x1(x)
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)
        return x

# Load the checkpoint to restore the model
def load_checkpoint(model, checkpoint_path, device='cpu'):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Checkpoint loaded from {checkpoint_path}")
    return model

# Save the heatmap
def save_heatmap(model, val_loader, filename='FCL3_heatmap.png', device='cpu'):
    model.eval()  # Set the model to evaluation mode
    pooled_features = []
    
    with torch.no_grad():
        for inputs, _ in val_loader:
            inputs = inputs.to(device)
            
            # Using autocast for mixed precision to reduce memory usage (optional)
            with autocast():
                features = model.conv1x1(inputs)
            
            pooled = features.mean(dim=1).cpu().numpy()  # Average pooling over channels
            pooled_features.append(pooled)
            
            # Clear CUDA cache to avoid memory overflow
            torch.cuda.empty_cache()
        
        pooled_features = np.concatenate(pooled_features, axis=0)
        heatmap = pooled_features.mean(axis=0)

    # Display and save heatmap
    plt.imshow(heatmap, cmap='viridis')
    plt.colorbar()
    plt.title('Feature Map Heatmap')
    plt.savefig(filename)
    print(f"Heatmap saved as {filename}")
    plt.close()

# Paths for dataset and checkpoint
input_test_data_dir = "/home/woody/iwso/iwso166h/project/patch_datasets/S10_patches/Test/"
checkpoint_path = './checkpoints/checkpoint_epoch_43.pth'  # Correct path to your checkpoint

# Data transformations and loader
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_dataset = ImageFolder(root=input_test_data_dir, transform=transform)

# Reduce batch size to fit memory if out of memory error occurs
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)  # Decreased batch size

# Load the trained model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = HeatmapFCResNet().to(device)
model = load_checkpoint(model, checkpoint_path, device=device)

# Generate and save the heatmap
save_heatmap(model, val_loader, filename='FCL3_heatmap.png', device=device)
