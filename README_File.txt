			Deep Learning to Improve Breast Cancer Detection on Screening Mammography Project Overview


This project aims to improve breast cancer detection using deep learning techniques applied to mammography images. We used the CBIS-DDSM dataset for model training and evaluation. The project includes data pre-processing, ROI mapping, patch classification, and whole-image classification.

Dataset:

The CBIS-DDSM dataset contains mammography images in DICOM format with craniocaudal (CC) and mediolateral oblique (MLO) views. The dataset was divided into training and test sets using a stratified method to maintain proportional representation of cancer cases.

Data Files:

CBISDDSM (Raw Data) 
CSV Files: 
calc_case_description_test_set.csv
calc_case_description_train_set.csv
mass_case_description_test_set.csv
mass_case_description_train_set.csv
dicom_info.csv
meta.csv

JPEG Files: 
Mammograms and corresponding Regions of Interest (ROIs)

Data Pre-processing:
The following pre-processing steps were performed:

1.Mapped ROIs to corresponding images using CSV and JPEG files.

2.Created separate training and testing datasets
Calc_test.py, Calc_train.py, Mass_test.py, Mass_train.py
Resulting folders: cal_testing, cal_training, mass_testing, mass_training

3.Combined training and testing datasets: 
cal_mass_test, cal_mass_train

4.Converted images to PNG format and resized them to 1152×896 pixels.

Patch Dataset Creation:
We created two types of patch datasets:
S1 Dataset: Pairs of patches, one centered on ROI and one background patch.
S10 Dataset: 10 sampled patches around ROI with at least 90% overlap, plus background patches.

Resulting folders include S1/Test, S1/Train, with categories (background, malignant mass, benign mass, malignant calcification, benign calcification).
Python script: S1_S10_creation.py

Patch Classifier Training:

3-Stage Training Strategy: 
1.Train final layer for 3 epochs (LR=1e-3)
2.Unfreeze top layers and train for 10 epochs (LR=1e-4)
3.Unfreeze all layers and train for 37 epochs (LR=1e-5)

Python Scripts: 
S1_Patch_classifier.py
S10_Patch_classifier.py

Results: 
ResNet50 Accuracy: 90.20% (Loss: 0.2635)
VGG16 Accuracy: 89.01% (Loss: 0.2712)

Whole-Image Classifier Training:
2-Stage Training Strategy: 
1.Train top layers for 30 epochs (LR=1e-4, weight decay=0.001)
2.Train all layers for 20 epochs (LR=1e-5, weight decay=0.01)

Python Scripts: 
S1_Whole_Image.py
S10_Whole_Image.py

Results: 
ResNet50 Accuracy: 71.44% (Loss: 0.6752)
VGG16 Accuracy: 72.00% (Loss: 0.6719)

Converting Patch to Whole Image Classifiers:

We tested several configurations for designing top layers in whole image classifiers using pre-trained ResNet50 patch classifiers. The process involved removing heatmaps and adding additional ResNet blocks on top of the patch classifier layers, followed by a global average pooling layer and a final classification output layer. We assessed model performance using per-image AUCs and confidence intervals (CI) from an independent test set.

ResNet-Based Networks
To evaluate the utility of ResNet50 patch classifiers trained on S1 and S10 datasets, we tested different ResNet block configurations for whole image classifiers. Initially, we used the [512-512-2048] × 1 configuration due to memory constraints.
We employed a bootstrapping method with 3000 iterations to calculate 95% confidence intervals (CIs) for AUCs. The whole image classifier trained on the S10 dataset demonstrated superior performance compared to the one trained on the S1 dataset, suggesting that S10 provides richer feature extraction.

Evaluating Heatmaps and Advanced Configurations:
We integrated heatmaps into the pipeline to evaluate feature importance. Models incorporating heatmaps and fully connected (FC) layers showed improved feature extraction, especially with block configurations like [64-64-256] × 2 and [128-128-512] × 2.

Visual Interpretation of Heatmaps:
Heatmaps provided insights into the regions contributing to model predictions:
Yellow: Highly important regions, focusing on ROIs.
Green: Moderately important areas near the ROI.
Blue: Regions of low or no importance, mostly background areas.

Top-performing models localized yellow regions around ROIs, signifying better clinical relevance, while scattered heatmaps correlated with lower AUCs.

A Layout of the Repository Structure:

├── CBISDDSM  # Raw dataset files (CSV, JPEG)
│   ├── calc_case_description_test_set.csv
│   ├── calc_case_description_train_set.csv
│   ├── mass_case_description_test_set.csv
│   ├── mass_case_description_train_set.csv
│   ├── dicom_info.csv
│   ├── meta.csv
├── Preprocessed_Data  # Cleaned & structured mammography images
│   ├── cal_testing
│   ├── cal_training
│   ├── mass_testing
│   ├── mass_training
│   ├── cal_mass_test
│   ├── cal_mass_train
├── Patch_Datasets  # Patch-based datasets (S1, S10)
│   ├── S1
│   │   ├── Test
│   │   ├── Train
│   ├── S10
│       ├── Test
│       ├── Train
├── Patch_Classifier_Resnet50_VGG16  # Patch classifier results
├── Whole_Image_Classification  # Whole image classifier results
├── AUC_FullyConnectedLayer   
├── AUC_InsertHeatmap
├── PerImage_AUC_ResNet50
├── Scripts  # Python scripts for pre-processing and training
│   ├── Calc_test.py
│   ├── Calc_train.py
│   ├── Mass_test.py
│   ├── Mass_train.py
│   ├── S1_S10_creation.py
│   ├── S1_Patch_classifier.py
│   ├── S10_Patch_classifier.py
│   ├── S1_Whole_Image.py
│   ├── S10_Whole_Image.py

Acknowledgments:
I would like to express my heartfelt gratitude to my supervisor, Mr. Jitin Jami, for his invaluable guidance, support, and encouragement throughout this project. His insights and expertise have been instrumental in shaping this research. 
This work was carried out at the Machine Learning and Data Analytics Lab (MaD Lab), Friedrich-Alexander-University (FAU) Erlangen-Nürnberg, Erlangen, Germany

Future Work:
Further fine-tuning of the models.
Exploring other architectures.
Integration with a clinical decision-support system.


