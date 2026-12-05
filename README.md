# Deep Learning to Improve Breast Cancer Detection on Screening Mammography

**Problem.** Mammograms are large, high-resolution images in which a lesion often covers only a tiny area. Whole-image labels alone give a model very little signal about *where* to look, which makes end-to-end training hard with limited data.

**Approach.** Following the method of [Shen et al. (2019)](https://doi.org/10.1038/s41598-019-48995-4), a two-step strategy on the CBIS-DDSM dataset: first train **patch classifiers** (ResNet50, VGG16) on small regions around annotated lesions, then convert them into **whole-image classifiers** by adding ResNet blocks, global average pooling and a classification head on top. Two patch-sampling strategies were compared, and every whole-image result is reported with bootstrapped 95% confidence intervals.

Carried out at the Machine Learning and Data Analytics Lab (MaD Lab), FAU Erlangen-Nürnberg.

---

## Results

All results below are on the **independent test set**.

**Patch classifiers (5 classes)**, accuracy with 95% bootstrap CI:

| Model | Initialisation | Patch set | Accuracy |
|---|---|---|---|
| ResNet50 | random | S1 | 0.56 [0.53, 0.58] |
| ResNet50 | ImageNet | S1 | 0.59 [0.56, 0.61] |
| ResNet50 | random | S10 | 0.63 [0.62, 0.64] |
| ResNet50 | ImageNet | S10 | **0.77 [0.76, 0.78]** |
| VGG16 | ImageNet | S10 | **0.77 [0.76, 0.78]** |

**Whole-image classifiers (ResNet50 patch classifier + top layers)**, per-image AUC:

| Patch set | Top layers | AUC [95% CI] |
|---|---|---|
| S1 | 2 × [512-512-2048] blocks | 0.71 [0.71, 0.72] |
| S10 | 2 × [512-512-2048] blocks | 0.76 [0.76, 0.77] |
| S10 | [256-256-256] × 1 + [128-128-128] × 1 | **0.78 [0.78, 0.78]** |

**Key finding:** training the patch classifier on **S10** (10 overlapping patches per lesion) instead of **S1** (one patch per lesion) gave the whole-image classifier richer features and a higher AUC. Pre-training on ImageNet was essential: on S10 it raised patch accuracy from 0.63 to 0.77. Heatmaps of the best models concentrated on the annotated lesion regions, while scattered heatmaps went together with lower AUCs.

---

## Method

**Data pre-processing**
- Mapped regions of interest (ROIs) to their mammograms using the CBIS-DDSM CSV metadata
- Built separate train and test sets for calcifications and masses, then combined them
- Converted images to PNG and resized them to 1152 × 896 pixels

**Patch datasets**
- **S1:** one patch centred on each ROI plus one background patch
- **S10:** 10 patches sampled around each ROI with at least 90% overlap, plus background patches
- 5 classes: background, benign mass, malignant mass, benign calcification, malignant calcification

**Patch classifier training (3 stages)**
1. Train the final layer for 3 epochs (learning rate 1e-3)
2. Unfreeze the top layers and train for 10 epochs (1e-4)
3. Unfreeze all layers and train for 37 epochs (1e-5)

**Whole-image classifier training (2 stages)**
1. Train the new top layers for 30 epochs (1e-4, weight decay 0.001)
2. Train all layers for 20 epochs (1e-5, weight decay 0.01)

**Evaluation**
- Per-image AUC on an independent test set, with 95% confidence intervals from 3,000 bootstrap iterations
- Compared several top-layer configurations, e.g. [512-512-2048] × 1, [512-512-1024] × 2, [64-64-256] × 2, [256-256-256] × 1, and different pooling sizes in the fully connected head
- Heatmaps to check which image regions drive the predictions

---

## Repository structure

```
├── Scripts/            # Pre-processing notebooks and training scripts
│   ├── Calc_train.ipynb, Calc_test.ipynb, mass_train.ipynb, mass_test.ipynb   # ROI mapping, train/test sets
│   ├── s1-s10_creation.ipynb                                                  # S1 and S10 patch datasets
│   ├── s1_/s10_Resnet_(not)pretrained.py, s10_VGG16_pretrained.py             # Patch classifiers
│   ├── S10_ [...] × n.py                                                       # Whole-image top-layer configurations
│   ├── 1x1_/2x2_/5x5_poolsize.py                                              # Fully connected head variants
│   └── confusion_matrix.py
├── Results/            # Training logs per experiment (patch, whole-image, per-image AUC, FC head)
└── Deep Learning to Improve Breast Cancer Detection on Screening Mammography.pdf   # Project report
```

**Tech stack:** Python, PyTorch, torchvision (ResNet50, VGG16), OpenCV, Pandas, NumPy

**Data:** the CBIS-DDSM dataset is not included in this repository because of its size. It is publicly available from The Cancer Imaging Archive. The notebooks use local paths that need to be adjusted.

---

## Acknowledgments

Many thanks to my supervisor, Jitin Jami, for his guidance and support throughout this project at the MaD Lab, FAU Erlangen-Nürnberg.
