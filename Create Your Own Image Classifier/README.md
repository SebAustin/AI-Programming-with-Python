# Create Your Own Image Classifier

A deep learning project that trains a neural network to classify flower images into 102 different categories. This project demonstrates how to build, train, and deploy a custom image classifier using PyTorch and pre-trained models.

## Project Overview

This project implements a complete image classification pipeline that:
- Loads and preprocesses a flower dataset with 102 categories
- Uses transfer learning with pre-trained CNN models (VGG16, VGG13, DenseNet121, AlexNet)
- Trains a custom classifier on top of the pre-trained features
- Saves and loads model checkpoints
- Makes predictions on new images with confidence scores

## Dataset

The project uses the [Oxford 102 Category Flower Dataset](http://www.robots.ox.ac.uk/~vgg/data/flowers/102/index.html) which contains:
- **Training set**: 6,552 images
- **Validation set**: 818 images  
- **Test set**: 819 images
- **Categories**: 102 different flower species

## Features

- **Transfer Learning**: Leverages pre-trained models for better performance
- **Data Augmentation**: Random rotations, crops, and flips for robust training
- **Flexible Architecture**: Support for multiple CNN architectures
- **Command Line Interface**: Easy-to-use training and prediction scripts
- **Model Checkpointing**: Save and resume training sessions
- **Visualization**: Training progress plots and prediction results

## Files Structure

```
Create Your Own Image Classifier/
├── Image Classifier Project.ipynb    # Jupyter notebook with complete implementation
├── train.py                          # Training script with command line interface
├── predict.py                        # Prediction script for inference
└── README.md                         # This file
```

## Requirements

- Python 3.6+
- PyTorch
- torchvision
- PIL (Pillow)
- matplotlib
- numpy
- argparse

## Installation

1. Clone the repository
2. Install required packages:
```bash
pip install torch torchvision pillow matplotlib numpy
```

## Usage

### Training a Model

```bash
# Basic training with default parameters
python train.py data_directory

# Custom training with specific parameters
python train.py data_directory --arch vgg16 --learning_rate 0.001 --hidden_units 512 --epochs 10 --gpu

# Save checkpoint to specific directory
python train.py data_directory --save_dir ./checkpoints
```

#### Training Parameters

- `data_directory`: Path to the flower dataset directory
- `--arch`: Model architecture (vgg16, vgg13, densenet121, alexnet)
- `--learning_rate`: Learning rate for training (default: 0.001)
- `--hidden_units`: Number of hidden units in classifier (default: 512)
- `--epochs`: Number of training epochs (default: 5)
- `--save_dir`: Directory to save checkpoints (default: current directory)
- `--gpu`: Use GPU for training if available

### Making Predictions

```bash
# Basic prediction
python predict.py /path/to/image.jpg checkpoint.pth

# Get top 3 predictions with category names
python predict.py /path/to/image.jpg checkpoint.pth --top_k 3 --category_names cat_to_name.json --gpu
```

#### Prediction Parameters

- `input`: Path to the input image
- `checkpoint`: Path to the saved model checkpoint
- `--top_k`: Number of top predictions to return (default: 5)
- `--category_names`: JSON file mapping categories to names (default: cat_to_name.json)
- `--gpu`: Use GPU for inference if available

## Model Performance

The trained models achieve high accuracy on the flower classification task:

- **Test Accuracy**: Up to 86.45% with VGG16
- **Training Time**: ~5 epochs for convergence
- **Model Size**: ~357 MB checkpoint file

## Architecture Details

### Supported Models

1. **VGG16**: 16-layer CNN with small 3x3 filters
2. **VGG13**: 13-layer CNN variant
3. **DenseNet121**: Dense convolutional network
4. **AlexNet**: 8-layer CNN architecture

### Classifier Design

The custom classifier consists of:
- Fully connected layers with ReLU activation
- Dropout layers for regularization
- LogSoftmax output layer for probability distribution

## Data Preprocessing

- **Training**: Random rotation (±30°), random crop, horizontal flip
- **Validation/Test**: Resize to 256px, center crop to 224x224
- **Normalization**: ImageNet statistics (mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225])

## Example Results

```
PREDICTION RESULTS
==================================================
 1. mexican aster          (Class  34): 0.923
 2. tree mallow            (Class  86): 0.069
 3. osteospermum           (Class  66): 0.006
 4. pink primrose          (Class   1): 0.001
 5. pelargonium            (Class  55): 0.000
==================================================

Most likely flower: mexican aster (Class 34)
Confidence: 0.923
```

## Jupyter Notebook

The `Image Classifier Project.ipynb` notebook provides a complete walkthrough of the project including:
- Data loading and preprocessing
- Model building and training
- Visualization of training progress
- Model testing and evaluation
- Checkpoint saving and loading
- Image prediction and visualization

## Future Enhancements

- Support for additional pre-trained models
- Data augmentation improvements
- Hyperparameter optimization
- Model ensemble methods
- Web interface for predictions
- Real-time camera classification

## License

This project is part of the AI Programming with Python course materials.
