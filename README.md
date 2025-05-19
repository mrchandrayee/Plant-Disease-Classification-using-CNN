# Plant Disease Classification using CNN

This repository contains a deep learning project that uses Convolutional Neural Networks (CNNs) to classify plant diseases from leaf images. The model is trained to identify various plant diseases and healthy plants to aid in early detection and treatment of plant ailments.

## Project Overview

This project implements a plant disease classification system using transfer learning with ResNet50V2 as the base model. The system can identify multiple disease categories in plants, with particular focus on Aloe Vera diseases. The training process employs various techniques including data augmentation, class weighting, and fine-tuning to achieve high accuracy.

## Dataset

The dataset consists of leaf images organized into multiple categories:
- Aloe Vera Healthy
- Aloe Vera with Leaf Spot
- Aloe Vera with Rust
- General healthy plants
- Infected plants (various diseases)

The dataset is split into three directories:
- `train/`: Used for training the model
- `valid/`: Used for validation during training
- `test/`: Used for final evaluation

## Model Architecture

The classification model uses transfer learning with the following architecture:
- **Base Model**: Pre-trained ResNet50V2 (without top layers)
- **Added Layers**:
  - Global Average Pooling
  - Batch Normalization
  - Dense layer (512 units, ReLU activation)
  - Dropout (0.5)
  - Dense layer (256 units, ReLU activation) 
  - Dropout (0.3)
  - Output layer (Softmax activation)

### Model Summary

```
Model: "sequential_1"
_________________________________________________________________
 Layer (type)                Output Shape              Param #   
=================================================================
 resnet50v2 (Functional)     (None, 7, 7, 2048)        23564800  
                                                                 
 global_average_pooling2d    (None, 2048)              0         
 
 batch_normalization         (None, 2048)              8192      
                                                                 
 dense (Dense)               (None, 512)               1049088   
                                                                 
 dropout (Dropout)           (None, 512)               0         
                                                                 
 dense_1 (Dense)             (None, 256)               131328    
                                                                 
 dropout_1 (Dropout)         (None, 256)               0         
                                                                 
 dense_2 (Dense)             (None, 5)                 1285      
                                                                 
=================================================================
Total params: 24,754,693
Trainable params: 15,629,317
Non-trainable params: 9,125,376
```

## Training Process

The training follows a two-phase approach:

### Phase 1: Initial Training
- Base model layers frozen (non-trainable)
- 10 epochs with a learning rate of 0.0003
- Data augmentation applied to training set
- Class weights used to handle imbalanced classes

### Phase 2: Fine-tuning
- Last 30 layers of base model unfrozen for training
- Reduced learning rate (0.00005)
- Additional epochs with early stopping
- Learning rate reduction on plateau

### Training Features
- **Data Augmentation**: Random flips, rotations, zoom, contrast, brightness, and translations
- **Regularization**: Dropout layers and batch normalization
- **Monitoring**: Early stopping, learning rate scheduling
- **Evaluation**: Top-1 and Top-2 accuracy metrics

## Results

### Classification Report

```
              precision    recall  f1-score   support

 Aloevera_Healthy       0.85      0.84      0.85        49
Aloevera_LeafSpot       0.76      0.85      0.80        46
    Aloevera_Rust       0.88      0.81      0.84        47
          healthy       0.83      0.91      0.87       100
         infected       0.93      0.86      0.89       132

         accuracy                           0.86       374
        macro avg       0.85      0.85      0.85       374
     weighted avg       0.87      0.86      0.86       374
```

### Performance Metrics
- Test Accuracy: 86%
- Balanced performance across disease categories
- Strong precision (0.93) for infected plant detection

### Visualizations

The project includes several visualizations to evaluate model performance:

1. **Training History**:  
   ![Training History](visualizations/training_history.png)  
   Shows the progression of accuracy, loss, and top-2 accuracy metrics during training.

2. **Confusion Matrix**:  
   ![Confusion Matrix](visualizations/confusion_matrix.png)  
   Visual representation of model predictions versus actual classes.

## Project Structure

```
.
├── README.md                # This file
├── requirements.txt         # Required dependencies
├── train_cnn.py             # Main training script
├── best_model.h5            # Best model from initial training
├── best_model_fine_tuned.h5 # Best model after fine-tuning
├── plant_disease_model_final.h5      # Finalized model
├── plant_disease_model_improved.h5   # Improved version of model
├── Datasets/                # Image datasets
│   ├── Aloe Rust/           # Disease category images
│   ├── Anthracnose/         # Disease category images
│   ├── Dataset for cactus/  # Cactus disease images
│   ├── Healthy/             # Healthy plant images
│   ├── Leaf Spot/           # Disease category images
│   ├── Sunburn/             # Disease category images
│   ├── test/                # Test dataset
│   ├── train/               # Training dataset
│   └── valid/               # Validation dataset
├── logs/                    # TensorBoard logs
└── visualizations/          # Performance visualizations
    ├── classification_report.txt  # Detailed performance metrics
    ├── confusion_matrix.png       # Confusion matrix visualization
    ├── model_summary.txt          # Model architecture details
    └── training_history.png       # Training performance graphs
```

## Setup and Usage

### Requirements

The following packages are required:
```
tensorflow
numpy
matplotlib
scikit-learn
seaborn
pandas
gdown
```

### Installation

Install the required packages:

```bash
pip install -r requirements.txt
```

### Dataset Download

The dataset can be downloaded from Google Drive using gdown:

```bash
# Install gdown
pip install gdown

# Download the folder
gdown --folder https://drive.google.com/drive/folders/1AliTzTB429TsjXnb0YkfLjL9dHxQj0xF

# Navigate to your datasets directory
cd /home/cnn/Datasets

# Extract all the zip files
unzip "*.zip"
```

### Training the Model

To train the model from scratch:

```bash
python train_cnn.py
```

This will:
1. Load and preprocess the dataset
2. Create the model architecture
3. Train in two phases (initial and fine-tuning)
4. Generate visualizations and evaluation metrics
5. Save the trained model

## Future Improvements

Potential enhancements for this project include:
- Extending the model to recognize more plant disease categories
- Implementing a lightweight mobile version for field diagnostics
- Creating a web interface for upload and analysis of plant images
- Integrating with agricultural IoT systems for automated monitoring
- Exploring additional model architectures (EfficientNet, Vision Transformer)

## License

This project is provided for educational and research purposes.

## Acknowledgments

The project utilizes TensorFlow and the pre-trained ResNet50V2 model developed by Microsoft Research.
