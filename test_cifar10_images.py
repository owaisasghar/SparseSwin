#!/usr/bin/env python3
"""
Test SparseSwin model on actual CIFAR-10 test images with visualizations
"""

import torch
import torchvision.transforms as transforms
from torchvision import datasets
import matplotlib.pyplot as plt
import numpy as np
import os
from PIL import Image
import random
from inference_sparseswin import SparseSwinInference

def get_cifar10_test_samples(num_samples=20, random_seed=42):
    """
    Get actual CIFAR-10 test samples for inference
    
    Args:
        num_samples: Number of test samples to get
        random_seed: Random seed for reproducible results
        
    Returns:
        List of (image, true_label, image_index) tuples
    """
    
    # Set random seed for reproducibility
    random.seed(random_seed)
    np.random.seed(random_seed)
    
    # CIFAR-10 class names
    class_names = [
        'airplane', 'automobile', 'bird', 'cat', 'deer',
        'dog', 'frog', 'horse', 'ship', 'truck'
    ]
    
    print("📥 Loading CIFAR-10 test dataset...")
    
    # Load CIFAR-10 test set without transforms (we'll apply them in inference)
    test_dataset = datasets.CIFAR10(
        root='./datasets/torch_cifar10/',
        train=False,
        download=True,
        transform=None  # No transform here, we'll handle it in inference
    )
    
    print(f"📊 Total test samples available: {len(test_dataset)}")
    
    # Get diverse samples (some from each class)
    samples_per_class = max(1, num_samples // 10)
    remaining_samples = num_samples - (samples_per_class * 10)
    
    selected_samples = []
    class_counts = [0] * 10
    
    # Get samples ensuring diversity across classes
    indices = list(range(len(test_dataset)))
    random.shuffle(indices)
    
    for idx in indices:
        image, label = test_dataset[idx]
        
        # Check if we need more samples from this class
        if class_counts[label] < samples_per_class:
            selected_samples.append((image, label, idx))
            class_counts[label] += 1
            
            if len(selected_samples) >= num_samples:
                break
    
    # Fill remaining slots randomly if needed
    while len(selected_samples) < num_samples and len(selected_samples) < len(test_dataset):
        idx = random.choice(indices)
        image, label = test_dataset[idx]
        if (image, label, idx) not in selected_samples:
            selected_samples.append((image, label, idx))
    
    print(f"✅ Selected {len(selected_samples)} diverse test samples")
    print("📈 Class distribution:")
    for i, class_name in enumerate(class_names):
        count = sum(1 for _, label, _ in selected_samples if label == i)
        print(f"  {class_name:12}: {count} samples")
    
    return selected_samples

def save_test_images_for_inference(test_samples, save_dir='cifar10_test_images'):
    """
    Save test images to disk so they can be used with the inference script
    
    Args:
        test_samples: List of (image, true_label, image_index) tuples
        save_dir: Directory to save images
        
    Returns:
        List of saved image paths with metadata
    """
    
    os.makedirs(save_dir, exist_ok=True)
    
    class_names = [
        'airplane', 'automobile', 'bird', 'cat', 'deer',
        'dog', 'frog', 'horse', 'ship', 'truck'
    ]
    
    saved_images = []
    
    for i, (image, true_label, test_idx) in enumerate(test_samples):
        # Convert PIL image if needed
        if not isinstance(image, Image.Image):
            image = transforms.ToPILImage()(image)
        
        # Create filename with true label and test index
        filename = f"test_{test_idx:05d}_{class_names[true_label]}.jpg"
        filepath = os.path.join(save_dir, filename)
        
        # Save image
        image.save(filepath)
        
        saved_images.append({
            'path': filepath,
            'true_label': true_label,
            'true_class': class_names[true_label],
            'test_index': test_idx
        })
    
    print(f"💾 Saved {len(saved_images)} test images to {save_dir}/")
    return saved_images

def run_inference_on_cifar10_test(model_path, num_samples=16):
    """
    Run comprehensive inference on actual CIFAR-10 test images
    
    Args:
        model_path: Path to trained SparseSwin model
        num_samples: Number of test samples to process
    """
    
    print("🧪 CIFAR-10 Test Image Inference")
    print("=" * 60)
    
    # Get test samples
    test_samples = get_cifar10_test_samples(num_samples)
    
    # Save images for inference
    saved_images = save_test_images_for_inference(test_samples)
    
    # Initialize inference
    print("\n🔧 Loading SparseSwin model...")
    inference = SparseSwinInference(model_path)
    
    # Run predictions
    print("\n🎯 Running inference on test images...")
    image_paths = [img['path'] for img in saved_images]
    results = inference.predict_batch(image_paths)
    
    # Combine results with ground truth
    detailed_results = []
    correct_predictions = 0
    
    for i, result in enumerate(results):
        ground_truth = saved_images[i]
        
        is_correct = result['predicted_class'] == ground_truth['true_label']
        if is_correct:
            correct_predictions += 1
        
        detailed_result = {
            **result,
            'true_label': ground_truth['true_label'],
            'true_class': ground_truth['true_class'],
            'test_index': ground_truth['test_index'],
            'is_correct': is_correct
        }
        detailed_results.append(detailed_result)
    
    # Print results summary
    accuracy = correct_predictions / len(results) * 100
    print(f"\n📊 Results Summary:")
    print(f"Total samples: {len(results)}")
    print(f"Correct predictions: {correct_predictions}")
    print(f"Accuracy: {accuracy:.2f}%")
    
    print(f"\n📋 Detailed Results:")
    for i, result in enumerate(detailed_results):
        status = "✅" if result['is_correct'] else "❌"
        print(f"  {i+1:2d}. {status} True: {result['true_class']:12} | "
              f"Pred: {result['predicted_label']:12} | "
              f"Conf: {result['confidence']:.4f} | "
              f"Test#{result['test_index']}")
    
    # Create visualizations
    print(f"\n🎨 Creating visualizations...")
    
    # Create results directory
    results_dir = 'cifar10_test_results'
    os.makedirs(results_dir, exist_ok=True)
    
    # 1. Grid visualization
    print("   📋 Creating batch grid visualization...")
    inference.visualize_batch_predictions(image_paths[:16], results_dir)
    
    # 2. Detailed report
    print("   📄 Creating detailed analysis report...")
    inference.create_detailed_report(image_paths[:6], f'{results_dir}/detailed_analysis.png')
    
    # 3. Custom accuracy visualization
    create_accuracy_visualization(detailed_results, f'{results_dir}/accuracy_analysis.png')
    
    print(f"\n✅ Analysis complete! Check '{results_dir}/' for visualizations")
    
    return detailed_results

def create_accuracy_visualization(detailed_results, save_path):
    """
    Create a custom visualization showing correct vs incorrect predictions
    """
    
    class_names = [
        'airplane', 'automobile', 'bird', 'cat', 'deer',
        'dog', 'frog', 'horse', 'ship', 'truck'
    ]
    
    # Separate correct and incorrect predictions
    correct = [r for r in detailed_results if r['is_correct']]
    incorrect = [r for r in detailed_results if not r['is_correct']]
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Overall accuracy pie chart
    ax1.pie([len(correct), len(incorrect)], 
            labels=[f'Correct ({len(correct)})', f'Incorrect ({len(incorrect)})'],
            colors=['lightgreen', 'lightcoral'],
            autopct='%1.1f%%')
    ax1.set_title('Overall Prediction Accuracy')
    
    # 2. Confidence distribution
    correct_conf = [r['confidence'] for r in correct]
    incorrect_conf = [r['confidence'] for r in incorrect]
    
    ax2.hist(correct_conf, alpha=0.7, label='Correct', color='green', bins=10)
    ax2.hist(incorrect_conf, alpha=0.7, label='Incorrect', color='red', bins=10)
    ax2.set_xlabel('Confidence Score')
    ax2.set_ylabel('Number of Predictions')
    ax2.set_title('Confidence Score Distribution')
    ax2.legend()
    
    # 3. Per-class accuracy
    class_accuracy = {}
    for class_name in class_names:
        class_results = [r for r in detailed_results if r['true_class'] == class_name]
        if class_results:
            class_correct = sum(1 for r in class_results if r['is_correct'])
            class_accuracy[class_name] = class_correct / len(class_results) * 100
        else:
            class_accuracy[class_name] = 0
    
    bars = ax3.bar(range(len(class_names)), [class_accuracy[name] for name in class_names])
    ax3.set_xlabel('Class')
    ax3.set_ylabel('Accuracy (%)')
    ax3.set_title('Per-Class Accuracy')
    ax3.set_xticks(range(len(class_names)))
    ax3.set_xticklabels(class_names, rotation=45, ha='right')
    ax3.set_ylim(0, 100)
    
    # Color bars based on accuracy
    for i, bar in enumerate(bars):
        accuracy = class_accuracy[class_names[i]]
        if accuracy >= 80:
            bar.set_color('green')
        elif accuracy >= 60:
            bar.set_color('orange')
        else:
            bar.set_color('red')
    
    # 4. Confusion patterns (for incorrect predictions)
    if incorrect:
        true_classes = [r['true_class'] for r in incorrect]
        pred_classes = [r['predicted_label'] for r in incorrect]
        
        confusion_text = "Common Misclassifications:\n"
        confusion_pairs = list(zip(true_classes, pred_classes))
        unique_pairs = list(set(confusion_pairs))
        
        for true_class, pred_class in unique_pairs[:8]:  # Show top 8
            count = confusion_pairs.count((true_class, pred_class))
            confusion_text += f"{true_class} → {pred_class}: {count}\n"
        
        ax4.text(0.1, 0.9, confusion_text, transform=ax4.transAxes, 
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
        ax4.set_title('Confusion Analysis')
        ax4.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"   📊 Accuracy analysis saved to: {save_path}")
    plt.close()

if __name__ == "__main__":
    # Default model path
    model_path = "SavedModel/cifar10/SparseSwin_reg_l1_lbd_1e-05_lf_2_49/model_47.pt"
    
    # Check if model exists
    if os.path.exists(model_path):
        print(f"🎯 Using model: {model_path}")
        results = run_inference_on_cifar10_test(model_path, num_samples=20)
    else:
        print(f"❌ Model not found: {model_path}")
        print("Please update the model path in this script.") 