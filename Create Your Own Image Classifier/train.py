#!/usr/bin/env python3
"""
Train a new network on a dataset and save the model as a checkpoint.

Usage:
    python train.py data_directory
    python train.py data_dir --save_dir save_directory
    python train.py data_dir --arch "vgg13"
    python train.py data_dir --learning_rate 0.01 --hidden_units 512 --epochs 20
    python train.py data_dir --gpu
"""

import argparse
import os
import sys
from utils import load_data, get_device
from model_utils import build_model, train_model, test_model, save_checkpoint


def get_input_args():
    """
    Parse command line arguments.
    
    Returns:
        argparse.Namespace: Parsed arguments
    """
    parser = argparse.ArgumentParser(description='Train a neural network on flower images')
    
    # Required arguments
    parser.add_argument('data_dir', type=str, help='Path to the data directory')
    
    # Optional arguments
    parser.add_argument('--save_dir', type=str, default='.', 
                       help='Directory to save checkpoints (default: current directory)')
    parser.add_argument('--arch', type=str, default='vgg16', 
                       choices=['vgg16', 'vgg13', 'densenet121', 'alexnet'],
                       help='Architecture to use (default: vgg16)')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Learning rate (default: 0.001)')
    parser.add_argument('--hidden_units', type=int, default=512,
                       help='Number of hidden units in classifier (default: 512)')
    parser.add_argument('--epochs', type=int, default=5,
                       help='Number of epochs to train (default: 5)')
    parser.add_argument('--gpu', action='store_true',
                       help='Use GPU for training if available')
    
    return parser.parse_args()


def main():
    """Main function to train the model."""
    # Parse command line arguments
    args = get_input_args()
    
    # Validate data directory
    if not os.path.exists(args.data_dir):
        print(f"Error: Data directory '{args.data_dir}' does not exist.")
        sys.exit(1)
    
    # Create save directory if it doesn't exist
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)
        print(f"Created save directory: {args.save_dir}")
    
    # Get device
    device = get_device(args.gpu)
    print(f"Using device: {device}")
    
    # Load data
    print("Loading data...")
    dataloaders, image_datasets = load_data(args.data_dir)
    
    # Get number of classes
    num_classes = len(image_datasets['train'].classes)
    print(f"Number of classes: {num_classes}")
    
    # Build model
    print(f"Building model with architecture: {args.arch}")
    model, input_size = build_model(
        arch=args.arch,
        hidden_units=args.hidden_units,
        num_classes=num_classes
    )
    
    print(f"Model architecture: {args.arch}")
    print(f"Hidden units: {args.hidden_units}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Epochs: {args.epochs}")
    
    # Train model
    print("\nStarting training...")
    trained_model, train_losses, val_losses, train_accs, val_accs = train_model(
        model=model,
        dataloaders=dataloaders,
        device=device,
        epochs=args.epochs,
        learning_rate=args.learning_rate
    )
    
    # Test model
    print("\nTesting model...")
    test_loss, test_accuracy = test_model(trained_model, dataloaders['test'], device)
    
    # Save checkpoint
    print("\nSaving checkpoint...")
    checkpoint_path = save_checkpoint(
        model=trained_model,
        image_datasets=image_datasets,
        arch=args.arch,
        hidden_units=args.hidden_units,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        test_accuracy=test_accuracy,
        save_dir=args.save_dir
    )
    
    # Check file size
    file_size = os.path.getsize(checkpoint_path) / (1024 * 1024)  # Size in MB
    print(f"Checkpoint file size: {file_size:.2f} MB")
    
    if file_size > 1024:  # If larger than 1GB
        print("Warning: Checkpoint is larger than 1GB. Consider reducing model size.")
    
    print("\nTraining completed successfully!")
    print(f"Final test accuracy: {test_accuracy:.2f}%")
    print(f"Checkpoint saved to: {checkpoint_path}")


if __name__ == '__main__':
    main()
