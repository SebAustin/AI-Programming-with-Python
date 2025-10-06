#!/usr/bin/env python3
"""
Predict flower name from an image using a trained neural network.

Usage:
    python predict.py /path/to/image checkpoint
    python predict.py input checkpoint --top_k 3
    python predict.py input checkpoint --category_names cat_to_name.json
    python predict.py input checkpoint --gpu
"""

import argparse
import os
import sys
from utils import get_device, load_category_names
from model_utils import load_checkpoint, predict


def get_input_args():
    """
    Parse command line arguments.
    
    Returns:
        argparse.Namespace: Parsed arguments
    """
    parser = argparse.ArgumentParser(description='Predict flower name from an image')
    
    # Required arguments
    parser.add_argument('input', type=str, help='Path to the input image')
    parser.add_argument('checkpoint', type=str, help='Path to the model checkpoint')
    
    # Optional arguments
    parser.add_argument('--top_k', type=int, default=5,
                       help='Return top K most likely classes (default: 5)')
    parser.add_argument('--category_names', type=str, default='cat_to_name.json',
                       help='Path to JSON file mapping categories to real names (default: cat_to_name.json)')
    parser.add_argument('--gpu', action='store_true',
                       help='Use GPU for inference if available')
    
    return parser.parse_args()


def main():
    """Main function to predict flower class."""
    # Parse command line arguments
    args = get_input_args()
    
    # Validate input image
    if not os.path.exists(args.input):
        print(f"Error: Input image '{args.input}' does not exist.")
        sys.exit(1)
    
    # Validate checkpoint
    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint '{args.checkpoint}' does not exist.")
        sys.exit(1)
    
    # Get device
    device = get_device(args.gpu)
    print(f"Using device: {device}")
    
    # Load checkpoint
    print("Loading checkpoint...")
    model, checkpoint_info = load_checkpoint(args.checkpoint, device)
    print(f"Model architecture: {checkpoint_info['arch']}")
    print(f"Hidden units: {checkpoint_info['hidden_units']}")
    print(f"Epochs trained: {checkpoint_info['epochs']}")
    print(f"Test accuracy: {checkpoint_info['test_accuracy']:.2f}%")
    
    # Load category names if provided
    if os.path.exists(args.category_names):
        cat_to_name = load_category_names(args.category_names)
        print(f"Loaded category names from: {args.category_names}")
    else:
        print(f"Warning: Category names file '{args.category_names}' not found.")
        cat_to_name = None
    
    # Make prediction
    print(f"\nPredicting flower class for: {args.input}")
    print(f"Returning top {args.top_k} predictions...")
    
    probabilities, class_indices = predict(args.input, model, device, args.top_k)
    
    # Convert indices to class labels
    idx_to_class = {v: k for k, v in model.class_to_idx.items()}
    class_labels = [idx_to_class[idx] for idx in class_indices]
    
    # Get flower names if available
    if cat_to_name:
        flower_names = [cat_to_name[label] for label in class_labels]
    else:
        flower_names = [f"Class {label}" for label in class_labels]
    
    # Display results
    print("\n" + "="*50)
    print("PREDICTION RESULTS")
    print("="*50)
    
    for i, (prob, class_label, flower_name) in enumerate(zip(probabilities, class_labels, flower_names)):
        print(f"{i+1:2d}. {flower_name:<25} (Class {class_label:3s}): {prob:.3f}")
    
    print("="*50)
    
    # Show the most likely prediction
    print(f"\nMost likely flower: {flower_names[0]} (Class {class_labels[0]})")
    print(f"Confidence: {probabilities[0]:.3f}")


if __name__ == '__main__':
    main()
