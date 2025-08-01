#!/usr/bin/env python3
"""
Demo script for SparseSwin inference with enhanced visualizations
"""

import torch
import torchvision.transforms as transforms
from torchvision import datasets
import matplotlib.pyplot as plt
import numpy as np
import os
from PIL import Image
from inference_sparseswin import SparseSwinInference

def save_cifar10_test_images(num_images=20, save_dir='demo_images'):
    """Save some CIFAR-10 test images to disk for demo purposes"""
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # CIFAR-10 class names
    class_names = [
        'airplane', 'automobile', 'bird', 'cat', 'deer',
        'dog', 'frog', 'horse', 'ship', 'truck'
    ]
    
    # Load CIFAR-10 test set (no normalization for saving)
    transform = transforms.Compose([
        transforms.ToPILImage()
    ])
    
    test_dataset = datasets.CIFAR10(
        root='./datasets/torch_cifar10/',
        train=False,
        download=True
    )
    
    # Save a few images from each class
    saved_images = []
    images_per_class = 2
    
    for class_idx in range(10):
        count = 0
        for i, (image, label) in enumerate(test_dataset):
            if label == class_idx and count < images_per_class:
                # Convert to PIL if needed
                if isinstance(image, torch.Tensor):
                    image = transforms.ToPILImage()(image)
                
                # Save image
                filename = f"{class_names[class_idx]}_{count+1}.jpg"
                filepath = os.path.join(save_dir, filename)
                image.save(filepath)
                saved_images.append(filepath)
                count += 1
                
                if len(saved_images) >= num_images:
                    break
        
        if len(saved_images) >= num_images:
            break
    
    print(f"Saved {len(saved_images)} demo images to {save_dir}/")
    return saved_images

def run_inference_demo(model_path):
    """Run a comprehensive inference demo"""
    
    print("🚀 SparseSwin Inference Demo")
    print("=" * 50)
    
    # Create demo images
    print("📁 Preparing demo images...")
    demo_images = save_cifar10_test_images(16, 'demo_images')
    
    # Initialize inference
    print("🔧 Loading SparseSwin model...")
    inference = SparseSwinInference(model_path)
    
    print("\n" + "=" * 50)
    print("🎯 DEMO 1: Single Image Prediction with Visualization")
    print("=" * 50)
    
    # Demo 1: Single image prediction
    single_image = demo_images[0]
    print(f"Predicting: {single_image}")
    
    result = inference.predict_single_image(single_image)
    print(f"✅ Predicted: {result['predicted_label']} (confidence: {result['confidence']:.4f})")
    
    # Create single image visualization
    inference.visualize_prediction(single_image, 'demo_results/single_prediction.png')
    
    print("\n" + "=" * 50)
    print("🎯 DEMO 2: Batch Grid Visualization")
    print("=" * 50)
    
    # Demo 2: Batch visualization (grid)
    batch_images = demo_images[:12]  # First 12 images
    print(f"Creating grid visualization for {len(batch_images)} images...")
    
    inference.visualize_batch_predictions(batch_images, 'demo_results')
    
    print("\n" + "=" * 50)
    print("🎯 DEMO 3: Detailed Report")
    print("=" * 50)
    
    # Demo 3: Detailed report (first 6 images for readability)
    detailed_images = demo_images[:6]
    print(f"Creating detailed report for {len(detailed_images)} images...")
    
    results = inference.create_detailed_report(detailed_images, 'demo_results/detailed_report.png')
    
    print("\n" + "=" * 50)
    print("🎯 DEMO 4: CIFAR-10 Test Set Evaluation")
    print("=" * 50)
    
    print("Evaluating on CIFAR-10 test set...")
    eval_results = inference.evaluate_on_cifar10_test(batch_size=64)
    
    print(f"\n📊 Evaluation Results:")
    print(f"Overall Accuracy: {eval_results['overall_accuracy']:.2f}%")
    print(f"Total samples: {eval_results['total_samples']}")
    print(f"Correct predictions: {eval_results['correct_predictions']}")
    
    print(f"\n📈 Per-class accuracies:")
    for class_name, accuracy in eval_results['class_accuracies'].items():
        print(f"  {class_name:12}: {accuracy:6.2f}%")
    
    print("\n" + "=" * 50)
    print("✅ Demo completed! Check the 'demo_results/' directory for visualizations.")
    print("=" * 50)
    
    return results, eval_results

def show_model_comparison():
    """Compare different models if multiple are available"""
    
    model_dir = "SavedModel/cifar10/"
    available_models = []
    
    # Find available models
    for item in os.listdir(model_dir):
        item_path = os.path.join(model_dir, item)
        if item.endswith('.pt') or item.endswith('.pth'):
            available_models.append(item_path)
        elif os.path.isdir(item_path):
            # Check if directory contains model files
            for subitem in os.listdir(item_path):
                if subitem.endswith('.pt') or subitem.endswith('.pth'):
                    available_models.append(os.path.join(item_path, subitem))
                    break
    
    print(f"\n🔍 Available models found:")
    for i, model in enumerate(available_models[:5]):  # Show first 5
        print(f"  {i+1}. {model}")
    
    return available_models

if __name__ == "__main__":
    # Default model path (update this to your trained model)
    default_model = "SavedModel/cifar10/SparseSwin_reg_l1_lbd_1e-05_lf_2_49/model_47.pt"
    
    print("🎨 SparseSwin Inference Visualization Demo")
    print("=" * 60)
    
    # Check if default model exists
    if os.path.exists(default_model):
        print(f"Using model: {default_model}")
        run_inference_demo(default_model)
    else:
        print(f"⚠️  Default model not found: {default_model}")
        print("\nLooking for available models...")
        available_models = show_model_comparison()
        
        if available_models:
            model_to_use = available_models[0]
            print(f"\n✅ Using first available model: {model_to_use}")
            run_inference_demo(model_to_use)
        else:
            print("❌ No trained models found!")
            print("Please train a model first or update the model path in this script.") 