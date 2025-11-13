import os
import torch
import random
from torchvision import datasets, transforms
from PIL import Image

# Paths for dataset and output directories
# Paths for dataset and output directories
input_train_data_dir = "/home/hpc/iwso/iwso166h/extracted_data/S_10/Train/"
input_test_data_dir = "/home/hpc/iwso/iwso166h/extracted_data/S_10/Test/"
output_train_patches_dir = "/home/hpc/iwso/iwso166h/patch_datasets/demo/Train/"
output_test_patches_dir = "/home/hpc/iwso/iwso166h/patch_datasets/demo/Test/"

# Hyperparameters
patch_size = (224, 224)  # Size of the patches

# Function to save patches from the dataset
def save_patches(dataset, split, output_dir, patch_size=(224, 224)):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Iterate through the dataset
    for idx, (image, label) in enumerate(dataset):
        # Convert image from Tensor to a numpy array (height, width, channels)
        image = image.permute(1, 2, 0).numpy()

        # Ensure the image is in the range [0, 255] and convert to uint8
        image = (image * 255).astype('uint8')  # Scaling to 0-255 and converting to uint8

        # Randomly extract patches
        height, width, _ = image.shape
        for _ in range(1):  # Save 10 patches per image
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
        transforms.ColorJitter(brightness=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    transform_val = transforms.Compose([
        transforms.Resize(patch_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_dataset = datasets.ImageFolder(input_train_data_dir, transform=transform_train)
    val_dataset = datasets.ImageFolder(input_test_data_dir, transform=transform_val)

    return train_dataset, val_dataset

# Main Function to Generate Patches
if __name__ == "__main__":
    # Step 1: Create datasets (train and test)
    train_dataset, val_dataset = create_data_loaders()

    # Step 2: Save patches for S10 Train and Test datasets
    print("Saving patches for S10 Train dataset...")
    save_patches(train_dataset, "Train", output_train_patches_dir, patch_size)

    print("Saving patches for S10 Test dataset...")
    save_patches(val_dataset, "Test", output_test_patches_dir, patch_size)
    
    print("Patch generation and saving completed.")
