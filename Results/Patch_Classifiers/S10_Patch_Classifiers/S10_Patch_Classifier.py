import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from PIL import Image
import random

# Paths for dataset and output directories
input_train_data_dir = "/home/hpc/iwso/iwso166h/extracted_data/S_10/Train/"
input_test_data_dir = "/home/hpc/iwso/iwso166h/extracted_data/S_10/Test/"
output_train_patches_dir = "/scratch/iwso/S10_patches/Train/"
output_test_patches_dir = "/scratch/iwso/S10_patches/Test/"


# Hyperparameters
batch_size = 32
image_size = (224, 224)
patch_size = (64, 64)
epochs_resnet = 50  # ResNet50 epochs
epochs_vgg = 50  # VGG16 epochs
learning_rates = [1e-3, 1e-4, 1e-5]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Function to save patches from the dataset
def save_patches(dataset, split, output_dir, patch_size=(64, 64)):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for idx, (image, label) in enumerate(dataset):
        # Convert image from Tensor to a numpy array (height, width, channels)
        image = image.permute(1, 2, 0).numpy()

        # Ensure the image is in the range [0, 255] and convert to uint8
        image = (image * 255).astype('uint8')  # Scaling to 0-255 and converting to uint8

        # Randomly extract patches
        height, width, _ = image.shape
        for _ in range(10):  # Save 10 patches per image
            x = random.randint(0, width - patch_size[0])
            y = random.randint(0, height - patch_size[1])
            patch = image[y:y + patch_size[1], x:x + patch_size[0]]
            
            # Convert to a PIL image (uint8)
            patch_img = Image.fromarray(patch)

            # Create folder for class if it doesn't exist
            class_folder = os.path.join(output_dir, dataset.classes[label])
            if not os.path.exists(class_folder):
                os.makedirs(class_folder)

            # Save patch as image
            patch_filename = f"{split}_patch_{idx}_{_}.png"
            patch_img.save(os.path.join(class_folder, patch_filename))

    print(f"Saved patches for {split} dataset.")


# Data Augmentation and Loaders
def create_data_loaders():
    transform_train = transforms.Compose([
        transforms.Resize(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(25),
        transforms.RandomResizedCrop(image_size[0], scale=(0.8, 1.2)),
        transforms.ColorJitter(brightness=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    transform_val = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_dataset = datasets.ImageFolder(input_train_data_dir, transform=transform_train)
    val_dataset = datasets.ImageFolder(input_test_data_dir, transform=transform_val)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    return train_loader, val_loader, train_dataset, val_dataset, len(train_dataset.classes)

# Training Function
def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs, stage_name):
    model = model.to(device)
    model.train()  # Ensure model is in training mode

    for epoch in range(num_epochs):
        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct_predictions += (preds == targets).sum().item()
            total_samples += targets.size(0)

        epoch_loss = running_loss / len(train_loader)
        epoch_accuracy = correct_predictions / total_samples
        print(f"Stage: {stage_name}, Epoch [{epoch + 1}/{num_epochs}], Loss: {epoch_loss:.4f}, Accuracy: {epoch_accuracy:.4f}")

    return model

# Main Function
if __name__ == "__main__":
    # Step 1: Create data loaders
    train_loader, val_loader, train_dataset, val_dataset, num_classes = create_data_loaders()

    # Step 2: Save patches for S10 Train and Test datasets
    print("Saving patches for S10 Train dataset...")
    save_patches(train_dataset, "Train", output_train_patches_dir, patch_size)

    print("Saving patches for S10 Test dataset...")
    save_patches(val_dataset, "Test", output_test_patches_dir, patch_size)

    # Step 3: Train ResNet50
    print("Training ResNet50...")
    resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    resnet.fc = nn.Linear(resnet.fc.in_features, num_classes)  # Update final layer
    resnet = resnet.to(device)

    # Define optimizer and criterion
    criterion = nn.CrossEntropyLoss()

    # Stage 1: Train the last layer
    optimizer_resnet = optim.Adam(resnet.fc.parameters(), lr=1e-3)
    resnet = train_model(resnet, train_loader, val_loader, criterion, optimizer_resnet, num_epochs=3, stage_name="ResNet50 Stage 1")

    # Stage 2: Train top layers
    for param in list(resnet.parameters())[-46:]:
        param.requires_grad = True
    optimizer_resnet = optim.Adam(filter(lambda p: p.requires_grad, resnet.parameters()), lr=1e-4)
    resnet = train_model(resnet, train_loader, val_loader, criterion, optimizer_resnet, num_epochs=10, stage_name="ResNet50 Stage 2")

    # Stage 3: Train all layers
    for param in resnet.parameters():
        param.requires_grad = True
    optimizer_resnet = optim.Adam(resnet.parameters(), lr=1e-5)
    resnet = train_model(resnet, train_loader, val_loader, criterion, optimizer_resnet, num_epochs=37, stage_name="ResNet50 Stage 3")

    # Step 4: Train VGG16
    print("Training VGG16...")
    vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
    vgg.classifier[6] = nn.Linear(vgg.classifier[6].in_features, num_classes)  # Update final layer
    vgg = vgg.to(device)

    # Stage 1: Train the last layer
    optimizer_vgg = optim.Adam(vgg.classifier[6].parameters(), lr=1e-3)
    vgg = train_model(vgg, train_loader, val_loader, criterion, optimizer_vgg, num_epochs=3, stage_name="VGG16 Stage 1")

    # Stage 2: Train top layers
    for param in list(vgg.parameters())[30:]:
        param.requires_grad = True
    optimizer_vgg = optim.Adam(filter(lambda p: p.requires_grad, vgg.parameters()), lr=1e-4)
    vgg = train_model(vgg, train_loader, val_loader, criterion, optimizer_vgg, num_epochs=10, stage_name="VGG16 Stage 2")

    # Stage 3: Train all layers
    for param in vgg.parameters():
        param.requires_grad = True
    optimizer_vgg = optim.Adam(vgg.parameters(), lr=1e-5)
    vgg = train_model(vgg, train_loader, val_loader, criterion, optimizer_vgg, num_epochs=37, stage_name="VGG16 Stage 3")
