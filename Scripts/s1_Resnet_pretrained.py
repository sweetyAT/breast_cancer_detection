import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score
import numpy as np
from torch.optim.lr_scheduler import StepLR

# Paths
data_dir = "/home/hpc/iwso/iwso166h/extracted_data/S_1"
train_data_dir = os.path.join(data_dir, "Train")
val_data_dir = os.path.join(data_dir, "Test")
model_save_path = "/home/hpc/iwso/iwso166h/models/s1_Resnet_pretrained.pth"

# Hyperparameters
num_epochs = 99
batch_size = 32
learning_rate = 0.001
num_classes = 5
patience = 5  # Early stopping patience
step_size = 7  # Learning rate step size for scheduler
gamma = 0.1  # Learning rate decay factor

# Device configuration
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Data Augmentation and Loading (with more transformations)
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(30),
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

train_dataset = datasets.ImageFolder(train_data_dir, transform=train_transform)
val_dataset = datasets.ImageFolder(val_data_dir, transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# Load Pre-trained ResNet50
model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# Learning Rate Scheduler
scheduler = StepLR(optimizer, step_size=step_size, gamma=gamma)

# Training Function
def train_model():
    best_accuracy = 0.0
    epochs_without_improvement = 0
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)

        epoch_loss = running_loss / len(train_dataset)

        # Validation
        val_accuracy = validate_model()
        print(f"Epoch {epoch + 1}/{num_epochs}, Loss: {epoch_loss:.4f}, Validation Accuracy: {val_accuracy:.4f}")

        # Save the best model
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save(model.state_dict(), model_save_path)
            epochs_without_improvement = 0  # Reset counter if accuracy improves
        else:
            epochs_without_improvement += 1

        # Early stopping
        if epochs_without_improvement >= patience:
            print(f"Early stopping at epoch {epoch + 1}. No improvement in validation accuracy.")
            break

        # Step the scheduler to reduce learning rate
        scheduler.step()

    print("Training complete. Best Validation Accuracy: {:.4f}".format(best_accuracy))

# Validation Function
def validate_model():
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total

# Bootstrapping for Confidence Interval
def bootstrap_accuracy(num_bootstrap=3000):
    print("Performing bootstrapping...")
    all_accuracies = []
    all_labels = []
    all_preds = []

    # Collect predictions
    model.eval()
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

    # Bootstrap sampling
    for _ in range(num_bootstrap):
        indices = np.random.choice(len(all_labels), len(all_labels), replace=True)
        sampled_labels = np.array(all_labels)[indices]
        sampled_preds = np.array(all_preds)[indices]
        all_accuracies.append(accuracy_score(sampled_labels, sampled_preds))

    ci_lower = np.percentile(all_accuracies, 2.5)
    ci_upper = np.percentile(all_accuracies, 97.5)
    print(f"Bootstrapped Accuracy: {np.mean(all_accuracies):.4f} [{ci_lower:.4f}, {ci_upper:.4f}]")

# Main Script Execution
if __name__ == "__main__":
    print("Starting training...")
    train_model()
    print("Training finished. Evaluating...")
    bootstrap_accuracy()
