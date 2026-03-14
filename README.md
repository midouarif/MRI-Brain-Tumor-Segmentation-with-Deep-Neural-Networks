# MRI Brain Tumor Segmentation with Deep Neural Networks

## Overview
This repository contains a deep learning pipeline designed to detect and localize brain tumors from MRI scans. The system uses a two-stage approach leveraging Convolutional Neural Networks (CNNs). First, it utilizes an image classification model (based on ResNet-50) to determine if a tumor is present in the MRI scan. If a tumor is detected, the image is passed to a semantic segmentation model (ResUNet) to precisely localize the tumor by generating a mask.

## Data Source
The model was trained on the [Brain MRI segmentation dataset from Kaggle](https://www.kaggle.com/mateuszbuda/lgg-mri-segmentation), which contains MRI scans along with their corresponding manual FLAIR abnormality segmentation masks.

## Methodology

### 1. Classification (Tumor Detection)
The first step of the pipeline evaluates whether an MRI scan contains a tumor before attempting segmentation. 
- **Model:** ResNet-50 (Transfer Learning)
- **Objective:** Prevent the segmentation model from processing healthy brain scans, thereby decreasing false positives.

### 2. Segmentation (Tumor Localization)
If the classifier determines a tumor is present, the scan is passed to the segmentation network.
- **Model:** ResUNet
- **Loss Function:** Custom Focal Tversky Loss. This approach effectively handles high class imbalance in medical image segmentation by giving more weight to false negatives and difficult examples.

## Repository Contents
- `Healthcare_AI.ipynb`: Jupyter Notebook containing the data exploration, model training, evaluation, and visualizations.
- `utilities.py`: Python script containing custom data generators, the dual-stage prediction logic, and the implementation of the Focal Tversky loss function.
- `resnet-50-MRI.json`: Saved architecture for the ResNet-50 classification model.
- `ResUNet-MRI.json`: Saved architecture for the ResUNet segmentation model.
- `data.csv` & `data_mask.csv`: CSV files managing image and mask paths/metadata.
- `README.md`: Project documentation.

## Getting Started

### Prerequisites
- Python 3.x
- TensorFlow / Keras
- OpenCV (`cv2`)
- Pandas, NumPy, Seaborn, Matplotlib
- scikit-image (`skimage`)

### Prediction Logic Workflow
The `prediction()` function in `utilities.py` runs the entire inference pipeline:
1. Reads and preprocesses the MRI image.
2. Passes it through the **Classifier**. If the confidence of "no defect" is high, the process stops.
3. If a defect is predicted, it passes the preprocessed image to the **Segmentation Model**.
4. Retrieves and returns the tumor mask.

## Acknowledgements
- Loss function inspired by [Focal Tversky Loss](https://github.com/nabsabraham/focal-tversky-unet/blob/master/losses.py).
- For a comprehensive understanding of AI in medical imaging, see [AI Multiple's Medical Imaging Guide](https://research.aimultiple.com/looking-for-better-medical-imaging-for-early-diagnostic-and-monitoring-contact-the-leading-vendors-here/).
- Resources on Transfer Learning: [Jason Brownlee's Guide](https://machinelearningmastery.com/transfer-learning-for-deep-learning/) and [Dipanjan Sarkar's Guide](https://towardsdatascience.com/a-comprehensive-hands-on-guide-to-transfer-learning-with-real-world-applications-in-deep-learning-212bf3b2f27a).
