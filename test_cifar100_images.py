#!/usr/bin/env python3
"""
Test SparseSwin model on actual CIFAR-100 test images with visualizations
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

# CIFAR-100 class names (100 classes organized in 20 superclasses)
CIFAR100_CLASSES = [
    'apple', 'aquarium_fish', 'baby', 'bear', 'beaver', 'bed', 'bee', 'beetle',
    'bicycle', 'bottle', 'bowl', 'boy', 'bridge', 'bus', 'butterfly', 'camel',
    'can', 'castle', 'caterpillar', 'cattle', 'chair', 'chimpanzee', 'clock',
    'cloud', 'cockroach', 'couch', 'crab', 'crocodile', 'cup', 'dinosaur',
    'dolphin', 'elephant', 'flatfish', 'forest', 'fox', 'girl', 'hamster',
    'house', 'kangaroo', 'keyboard', 'lamp', 'lawn_mower', 'leopard', 'lion',
    'lizard', 'lobster', 'man', 'maple_tree', 'motorcycle', 'mountain', 'mouse',
    'mushroom', 'oak_tree', 'orange', 'orchid', 'otter', 'palm_tree', 'pear',
    'pickup_truck', 'pine_tree', 'plain', 'plate', 'poppy', 'porcupine',
    'possum', 'rabbit', 'raccoon', 'ray', 'road', 'rocket', 'rose',
    'sea', 'seal', 'shark', 'shrew', 'skunk', 'skyscraper', 'snail', 'snake',
    'spider', 'squirrel', 'streetcar', 'sunflower', 'sweet_pepper', 'table',
    'tank', 'telephone', 'television', 'tiger', 'tractor', 'train', 'trout',
    'tulip', 'turtle', 'wardrobe', 'whale', 'willow_tree', 'wolf', 'woman',
    'worm'
]

# CIFAR-100 superclass groupings for better analysis
CIFAR100_SUPERCLASSES = {
    'aquatic_mammals': ['beaver', 'dolphin', 'otter', 'seal', 'whale'],
    'fish': ['aquarium_fish', 'flatfish', 'ray', 'shark', 'trout'],
    'flowers': ['orchid', 'poppy', 'rose', 'sunflower', 'tulip'],
    'food_containers': ['bottle', 'bowl', 'can', 'cup', 'plate'],
    'fruit_and_vegetables': ['apple', 'mushroom', 'orange', 'pear', 'sweet_pepper'],
    'household_electrical_devices': ['clock', 'keyboard', 'lamp', 'telephone', 'television'],
    'household_furniture': ['bed', 'chair', 'couch', 'table', 'wardrobe'],
    'insects': ['bee', 'beetle', 'butterfly', 'caterpillar', 'cockroach'],
    'large_carnivores': ['bear', 'leopard', 'lion', 'tiger', 'wolf'],
    'large_man-made_outdoor_things': ['bridge', 'castle', 'house', 'road', 'skyscraper'],
    'large_natural_outdoor_scenes': ['cloud', 'forest', 'mountain', 'plain', 'sea'],
    'large_omnivores_and_herbivores': ['camel', 'cattle', 'chimpanzee', 'elephant', 'kangaroo'],
    'medium_mammals': ['fox', 'porcupine', 'possum', 'raccoon', 'skunk'],
    'non-insect_invertebrates': ['crab', 'lobster', 'snail', 'spider', 'worm'],
    'people': ['baby', 'boy', 'girl', 'man', 'woman'],
    'reptiles': ['crocodile', 'dinosaur', 'lizard', 'snake', 'turtle'],
    'small_mammals': ['hamster', 'mouse', 'rabbit', 'shrew', 'squirrel'],
    'trees': ['maple_tree', 'oak_tree', 'palm_tree', 'pine_tree', 'willow_tree'],
    'vehicles_1': ['bicycle', 'bus', 'motorcycle', 'pickup_truck', 'train'],
    'vehicles_2': ['lawn_mower', 'rocket', 'streetcar', 'tank', 'tractor']
}

class CIFAR100SparseSwinInference(SparseSwinInference):
    """Extended inference class for CIFAR-100 with 100 classes"""
    
    def __init__(self, model_path, device='auto'):
        # Set device first
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        print(f"Using device: {self.device}")
        
        # Set CIFAR-100 class names
        self.class_names = CIFAR100_CLASSES
        
        # Model configuration for CIFAR-100
        self.model_config = {
            'image_resolution': 224,
            'swin_type': 'tiny',
            'num_classes': 100,  # 100 classes for CIFAR-100
            'ltoken_num': 49,
            'ltoken_dims': 256,
            'num_heads': 16,
            'qkv_bias': True,
            'lf': 2,
            'attn_drop_prob': 0.0,
            'lin_drop_prob': 0.0,
            'freeze_12': True
        }
        
        # Load model with correct config
        self.model = self._load_model(model_path)
        
        # Setup preprocessing
        self.preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], 
                std=[0.229, 0.224, 0.225]
            )
        ])

def get_cifar100_test_samples(num_samples=50, random_seed=42):
    """
    Get actual CIFAR-100 test samples for inference
    
    Args:
        num_samples: Number of test samples to get
        random_seed: Random seed for reproducible results
        
    Returns:
        List of (image, true_label, image_index) tuples
    """
    
    # Set random seed for reproducibility
    random.seed(random_seed)
    np.random.seed(random_seed)
    
    print("📥 Loading CIFAR-100 test dataset...")
    
    # Load CIFAR-100 test set without transforms
    test_dataset = datasets.CIFAR100(
        root='./datasets/torch_cifar100/',
        train=False,
        download=True,
        transform=None
    )
    
    print(f"📊 Total test samples available: {len(test_dataset)}")
    
    # Get diverse samples across different superclasses
    selected_samples = []
    superclass_counts = {sc: 0 for sc in CIFAR100_SUPERCLASSES.keys()}
    max_per_superclass = max(1, num_samples // 20)  # 20 superclasses
    
    # Get samples ensuring diversity across superclasses
    indices = list(range(len(test_dataset)))
    random.shuffle(indices)
    
    for idx in indices:
        image, label = test_dataset[idx]
        class_name = CIFAR100_CLASSES[label]
        
        # Find which superclass this belongs to
        superclass = None
        for sc, classes in CIFAR100_SUPERCLASSES.items():
            if class_name in classes:
                superclass = sc
                break
        
        # Check if we need more samples from this superclass
        if superclass and superclass_counts[superclass] < max_per_superclass:
            selected_samples.append((image, label, idx))
            superclass_counts[superclass] += 1
            
            if len(selected_samples) >= num_samples:
                break
    
    # Fill remaining slots randomly if needed
    while len(selected_samples) < num_samples and len(selected_samples) < len(test_dataset):
        idx = random.choice(indices)
        image, label = test_dataset[idx]
        if (image, label, idx) not in selected_samples:
            selected_samples.append((image, label, idx))
    
    print(f"✅ Selected {len(selected_samples)} diverse test samples")
    
    # Show superclass distribution
    print("📈 Superclass distribution:")
    for sc in CIFAR100_SUPERCLASSES.keys():
        count = sum(1 for _, label, _ in selected_samples 
                   if CIFAR100_CLASSES[label] in CIFAR100_SUPERCLASSES[sc])
        if count > 0:
            print(f"  {sc:30}: {count} samples")
    
    return selected_samples

def save_test_images_for_inference(test_samples, save_dir='cifar100_test_images'):
    """
    Save test images to disk for inference
    """
    
    os.makedirs(save_dir, exist_ok=True)
    saved_images = []
    
    for i, (image, true_label, test_idx) in enumerate(test_samples):
        # Convert PIL image if needed
        if not isinstance(image, Image.Image):
            image = transforms.ToPILImage()(image)
        
        # Create filename with true label and test index
        filename = f"test_{test_idx:05d}_{CIFAR100_CLASSES[true_label]}.jpg"
        filepath = os.path.join(save_dir, filename)
        
        # Save image
        image.save(filepath)
        
        saved_images.append({
            'path': filepath,
            'true_label': true_label,
            'true_class': CIFAR100_CLASSES[true_label],
            'test_index': test_idx
        })
    
    print(f"💾 Saved {len(saved_images)} test images to {save_dir}/")
    return saved_images

def run_inference_on_cifar100_test(model_path, num_samples=30):
    """
    Run comprehensive inference on actual CIFAR-100 test images
    """
    
    print("🧪 CIFAR-100 Test Image Inference")
    print("=" * 60)
    
    # Get test samples
    test_samples = get_cifar100_test_samples(num_samples)
    
    # Save images for inference
    saved_images = save_test_images_for_inference(test_samples)
    
    # Initialize inference
    print("\n🔧 Loading SparseSwin model for CIFAR-100...")
    inference = CIFAR100SparseSwinInference(model_path)
    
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
        print(f"  {i+1:2d}. {status} True: {result['true_class']:20} | "
              f"Pred: {result['predicted_label']:20} | "
              f"Conf: {result['confidence']:.4f} | "
              f"Test#{result['test_index']}")
    
    # Create visualizations
    print(f"\n🎨 Creating visualizations...")
    
    # Create results directory
    results_dir = 'cifar100_test_results'
    os.makedirs(results_dir, exist_ok=True)
    
    # 1. Grid visualization (fewer images due to complexity)
    print("   📋 Creating batch grid visualization...")
    inference.visualize_batch_predictions(image_paths[:16], results_dir)
    
    # 2. Detailed report (fewer images for readability)
    print("   📄 Creating detailed analysis report...")
    inference.create_detailed_report(image_paths[:4], f'{results_dir}/detailed_analysis.png')
    
    # 3. Custom CIFAR-100 accuracy visualization
    create_cifar100_accuracy_visualization(detailed_results, f'{results_dir}/accuracy_analysis.png')
    
    # 4. Superclass analysis
    create_superclass_analysis(detailed_results, f'{results_dir}/superclass_analysis.png')
    
    print(f"\n✅ Analysis complete! Check '{results_dir}/' for visualizations")
    
    return detailed_results

def create_cifar100_accuracy_visualization(detailed_results, save_path):
    """
    Create CIFAR-100 specific accuracy visualization
    """
    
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
    
    # 3. Top-k accuracy analysis
    top_k_accuracies = []
    k_values = [1, 3, 5, 10, 20]
    
    for k in k_values:
        correct_in_topk = 0
        for result in detailed_results:
            top_k_indices = np.argsort(result['probabilities'])[::-1][:k]
            if result['true_label'] in top_k_indices:
                correct_in_topk += 1
        accuracy = correct_in_topk / len(detailed_results) * 100
        top_k_accuracies.append(accuracy)
    
    ax3.plot(k_values, top_k_accuracies, marker='o', linewidth=2, markersize=8)
    ax3.set_xlabel('Top-K')
    ax3.set_ylabel('Accuracy (%)')
    ax3.set_title('Top-K Accuracy')
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim(0, 100)
    
    # 4. Common misclassifications
    if incorrect:
        true_classes = [r['true_class'] for r in incorrect]
        pred_classes = [r['predicted_label'] for r in incorrect]
        
        confusion_text = "Common Misclassifications:\n"
        confusion_pairs = list(zip(true_classes, pred_classes))
        
        # Count most common misclassifications
        from collections import Counter
        common_mistakes = Counter(confusion_pairs).most_common(8)
        
        for (true_class, pred_class), count in common_mistakes:
            confusion_text += f"{true_class[:12]} → {pred_class[:12]}: {count}\n"
        
        ax4.text(0.05, 0.95, confusion_text, transform=ax4.transAxes, 
                fontsize=9, verticalalignment='top',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
        ax4.set_title('Confusion Analysis')
        ax4.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"   📊 CIFAR-100 accuracy analysis saved to: {save_path}")
    plt.close()

def create_superclass_analysis(detailed_results, save_path):
    """
    Create superclass-level analysis for CIFAR-100
    """
    
    # Calculate superclass accuracies
    superclass_stats = {}
    
    for sc, classes in CIFAR100_SUPERCLASSES.items():
        sc_results = [r for r in detailed_results if r['true_class'] in classes]
        if sc_results:
            sc_correct = sum(1 for r in sc_results if r['is_correct'])
            superclass_stats[sc] = {
                'total': len(sc_results),
                'correct': sc_correct,
                'accuracy': sc_correct / len(sc_results) * 100
            }
    
    if not superclass_stats:
        return
    
    # Create visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    
    # 1. Superclass accuracy bar chart
    sc_names = list(superclass_stats.keys())
    accuracies = [superclass_stats[sc]['accuracy'] for sc in sc_names]
    sample_counts = [superclass_stats[sc]['total'] for sc in sc_names]
    
    bars = ax1.barh(range(len(sc_names)), accuracies)
    ax1.set_yticks(range(len(sc_names)))
    ax1.set_yticklabels([name.replace('_', ' ').title() for name in sc_names])
    ax1.set_xlabel('Accuracy (%)')
    ax1.set_title('Accuracy by Superclass')
    ax1.set_xlim(0, 100)
    
    # Color bars based on accuracy
    for i, bar in enumerate(bars):
        accuracy = accuracies[i]
        if accuracy >= 80:
            bar.set_color('green')
        elif accuracy >= 60:
            bar.set_color('orange')
        elif accuracy >= 40:
            bar.set_color('yellow')
        else:
            bar.set_color('red')
        
        # Add sample count as text
        ax1.text(accuracy + 2, i, f'({sample_counts[i]})', 
                va='center', fontsize=8)
    
    # 2. Sample distribution
    ax2.bar(range(len(sc_names)), sample_counts, alpha=0.7)
    ax2.set_xticks(range(len(sc_names)))
    ax2.set_xticklabels([name.replace('_', ' ')[:15] for name in sc_names], 
                       rotation=45, ha='right')
    ax2.set_ylabel('Number of Test Samples')
    ax2.set_title('Test Sample Distribution by Superclass')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"   📊 Superclass analysis saved to: {save_path}")
    plt.close()

if __name__ == "__main__":
    # Default model path for CIFAR-100
    model_path = "SavedModel/cifar100/SparseSwin_reg_l1_lbd_1e-05_lf_2_49/model_23.pt"
    
    # Check if model exists
    if os.path.exists(model_path):
        print(f"🎯 Using CIFAR-100 model: {model_path}")
        results = run_inference_on_cifar100_test(model_path, num_samples=30)
    else:
        print(f"❌ Model not found: {model_path}")
        print("\nAvailable models:")
        cifar100_dir = "SavedModel/cifar100/"
        if os.path.exists(cifar100_dir):
            for item in os.listdir(cifar100_dir):
                item_path = os.path.join(cifar100_dir, item)
                if item.endswith('.pt') or item.endswith('.pth'):
                    print(f"  - {item_path}")
                elif os.path.isdir(item_path):
                    for subitem in os.listdir(item_path):
                        if subitem.endswith('.pt') or subitem.endswith('.pth'):
                            print(f"  - {os.path.join(item_path, subitem)}")
        print("Please update the model path in this script.") 