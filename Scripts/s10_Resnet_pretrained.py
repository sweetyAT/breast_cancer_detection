import torch
import torch.nn as nn
from torch.optim import Adam
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, random_split
import numpy as np
import random

# Paths
data_dir = "/home/hpc/iwso/iwso166h/extracted_data/S_10"
save_path = "/home/hpc/iwso/iwso166h/models/s10_Resnet_pretrained.pth"
bootstrap_save_path = "bootstrap_results_percentage.npy"

# Parameters
num_classes = 5
batch_size = 64
learning_rate = 0.001
num_epochs = 24
early_stopping_patience = 5
num_bootstrap_samples = 300  # Adjusted for time constraints

# Data Transforms
data_transforms = {
    "train": transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]),
    "val": transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]),
}

# Load Dataset
dataset = datasets.ImageFolder(data_dir, transform=data_transforms["train"])
val_size = int(0.2 * len(dataset))
train_size = len(dataset) - val_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size)

# Model Setup (with pretrained weights)
model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, num_classes)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# Loss and Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = Adam(model.parameters(), lr=learning_rate)


# Training and Validation Function
def train_and_validate(model, train_loader, val_loader, criterion, optimizer, save_path):
    print("Starting training...")
    best_accuracy = 0.0
    best_epoch = 0
    patience_counter = 0

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        # Training loop
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        # Validation loop
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = correct / total
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {running_loss:.4f}, Validation Accuracy: {accuracy:.4f}")

        # Save the model periodically or if accuracy improves
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_epoch = epoch + 1
            patience_counter = 0
            torch.save(model.state_dict(), save_path)
            print(f"Model saved at epoch {epoch+1} with accuracy: {accuracy:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                print(f"Early stopping at epoch {epoch+1}. No improvement in validation accuracy.")
                break

    print(f"Training complete. Best Validation Accuracy: {best_accuracy:.4f} at Epoch {best_epoch}")
    return best_accuracy, best_epoch


# Bootstrapping Function
def bootstrap_accuracy(model, val_loader, num_samples, save_path):
    print("\nPerforming bootstrapping...")
    model.eval()
    all_accuracies = []

    for _ in range(num_samples):
        correct = 0
        total = 0
        sampled_indices = random.choices(range(len(val_loader.dataset)), k=len(val_loader.dataset))
        sampled_loader = DataLoader(
            torch.utils.data.Subset(val_loader.dataset, sampled_indices),
            batch_size=1  # Batch size = 1 for resampling
        )

        with torch.no_grad():
            for images, labels in sampled_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = (correct / total) * 100  # Convert to percentage
        all_accuracies.append(accuracy)

    mean_acc = np.mean(all_accuracies)
    lower = np.percentile(all_accuracies, 2.5)
    upper = np.percentile(all_accuracies, 97.5)
    print(f"Bootstrapped Accuracy: {mean_acc:.2f}% [95% CI: {lower:.2f}%, {upper:.2f}%]")

    # Save results as percentages
    np.save(save_path, all_accuracies)

    return mean_acc, (lower, upper)


# Main Execution
if __name__ == "__main__":
    best_accuracy, best_epoch = train_and_validate(model, train_loader, val_loader, criterion, optimizer, save_path)
    bootstrap_mean, bootstrap_ci = bootstrap_accuracy(model, val_loader, num_bootstrap_samples, bootstrap_save_path)
    print("\nBootstrapping results saved in:", bootstrap_save_path)
