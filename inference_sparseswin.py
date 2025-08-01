import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from torchvision import datasets
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os
import argparse
from Models.SparseSwin import SparseSwin
import build_model as build
import glob

class SparseSwinInference:
    def __init__(self, model_path, device='auto'):
        """
        Initialize SparseSwin inference
        
        Args:
            model_path: Path to the trained model file
            device: Device to run inference on ('auto', 'cuda', 'cpu')
        """
        # Set device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        print(f"Using device: {self.device}")
        
        # CIFAR-10 class names
        self.class_names = [
            'airplane', 'automobile', 'bird', 'cat', 'deer',
            'dog', 'frog', 'horse', 'ship', 'truck'
        ]
        
        # Model configuration (based on training script)
        self.model_config = {
            'image_resolution': 224,
            'swin_type': 'tiny',
            'num_classes': 10,
            'ltoken_num': 49,
            'ltoken_dims': 256,
            'num_heads': 16,
            'qkv_bias': True,
            'lf': 2,
            'attn_drop_prob': 0.0,
            'lin_drop_prob': 0.0,
            'freeze_12': True
        }
        
        # Load model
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
        
    def _load_model(self, model_path):
        """Load the trained SparseSwin model"""
        print(f"Loading model from: {model_path}")
        
        # Build model architecture
        model = build.buildSparseSwin(
            image_resolution=self.model_config['image_resolution'],
            swin_type=self.model_config['swin_type'],
            num_classes=self.model_config['num_classes'],
            ltoken_num=self.model_config['ltoken_num'],
            ltoken_dims=self.model_config['ltoken_dims'],
            num_heads=self.model_config['num_heads'],
            qkv_bias=self.model_config['qkv_bias'],
            lf=self.model_config['lf'],
            attn_drop_prob=self.model_config['attn_drop_prob'],
            lin_drop_prob=self.model_config['lin_drop_prob'],
            freeze_12=self.model_config['freeze_12'],
            device=self.device
        )
        
        # Load trained weights
        if model_path.endswith('.pth'):
            # For .pth files (full model save)
            checkpoint = torch.load(model_path, map_location=self.device)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
        else:
            # For .pt files (state dict save)
            state_dict = torch.load(model_path, map_location=self.device)
            model.load_state_dict(state_dict)
        
        model.eval()
        print("Model loaded successfully!")
        return model
    
    def predict_single_image(self, image_path):
        """
        Predict a single image
        
        Args:
            image_path: Path to image file
            
        Returns:
            dict: Prediction results
        """
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        input_tensor = self.preprocess(image).unsqueeze(0).to(self.device)
        
        # Run inference
        with torch.no_grad():
            outputs, attention_weights, sparse_tokens = self.model(input_tensor)
            probabilities = F.softmax(outputs, dim=1)
            
        # Get prediction results
        confidence, predicted_class = torch.max(probabilities, 1)
        
        # Handle attention_weights properly (might be list or tensor)
        attn_weights_np = None
        if attention_weights is not None:
            if isinstance(attention_weights, list):
                # If it's a list of tensors, convert each to numpy
                attn_weights_np = [w.cpu().numpy() if hasattr(w, 'cpu') else w for w in attention_weights]
            elif hasattr(attention_weights, 'cpu'):
                # If it's a tensor, convert to numpy
                attn_weights_np = attention_weights.cpu().numpy()
            else:
                attn_weights_np = attention_weights

        # Handle sparse_tokens properly (might be list or tensor)
        sparse_tokens_np = None
        if sparse_tokens is not None:
            if isinstance(sparse_tokens, list):
                # If it's a list of tensors, convert each to numpy
                sparse_tokens_np = [s.cpu().numpy() if hasattr(s, 'cpu') else s for s in sparse_tokens]
            elif hasattr(sparse_tokens, 'cpu'):
                # If it's a tensor, convert to numpy
                sparse_tokens_np = sparse_tokens.cpu().numpy()
            else:
                sparse_tokens_np = sparse_tokens

        return {
            'predicted_class': predicted_class.item(),
            'predicted_label': self.class_names[predicted_class.item()],
            'confidence': confidence.item(),
            'probabilities': probabilities.cpu().numpy()[0],
            'attention_weights': attn_weights_np,
            'sparse_tokens': sparse_tokens_np
        }
    
    def predict_batch(self, image_paths):
        """
        Predict multiple images
        
        Args:
            image_paths: List of image paths
            
        Returns:
            list: List of prediction results
        """
        results = []
        for image_path in image_paths:
            result = self.predict_single_image(image_path)
            result['image_path'] = image_path
            results.append(result)
        return results
    
    def evaluate_on_cifar10_test(self, batch_size=32):
        """
        Evaluate model on CIFAR-10 test set
        
        Args:
            batch_size: Batch size for evaluation
            
        Returns:
            dict: Evaluation results
        """
        print("Loading CIFAR-10 test dataset...")
        
        # Load CIFAR-10 test set
        test_dataset = datasets.CIFAR10(
            root='./datasets/torch_cifar10/',
            train=False,
            transform=self.preprocess,
            download=True
        )
        
        test_loader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        # Evaluation
        correct = 0
        total = 0
        class_correct = [0] * 10
        class_total = [0] * 10
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs, _, _ = self.model(images)
                _, predicted = torch.max(outputs, 1)
                
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                # Per-class accuracy
                c = (predicted == labels).squeeze()
                for i in range(labels.size(0)):
                    label = labels[i]
                    class_correct[label] += c[i].item()
                    class_total[label] += 1
        
        # Calculate accuracies
        overall_accuracy = 100 * correct / total
        class_accuracies = {}
        for i in range(10):
            if class_total[i] > 0:
                class_accuracies[self.class_names[i]] = 100 * class_correct[i] / class_total[i]
        
        return {
            'overall_accuracy': overall_accuracy,
            'class_accuracies': class_accuracies,
            'total_samples': total,
            'correct_predictions': correct
        }
    
    def visualize_prediction(self, image_path, save_path=None):
        """
        Visualize prediction with confidence scores
        
        Args:
            image_path: Path to image
            save_path: Path to save visualization (optional)
        """
        # Get prediction
        result = self.predict_single_image(image_path)
        
        # Load original image
        image = Image.open(image_path).convert('RGB')
        
        # Create figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Show original image
        ax1.imshow(image)
        ax1.set_title(f"Original Image\nPredicted: {result['predicted_label']}\nConfidence: {result['confidence']:.3f}")
        ax1.axis('off')
        
        # Show confidence scores
        probabilities = result['probabilities']
        bars = ax2.bar(range(len(self.class_names)), probabilities)
        ax2.set_xlabel('Classes')
        ax2.set_ylabel('Probability')
        ax2.set_title('Class Probabilities')
        ax2.set_xticks(range(len(self.class_names)))
        ax2.set_xticklabels(self.class_names, rotation=45, ha='right')
        
        # Highlight predicted class
        bars[result['predicted_class']].set_color('red')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Visualization saved to: {save_path}")
        else:
            plt.show()
    
    def visualize_batch_predictions(self, image_paths, save_dir=None, max_images=16):
        """
        Visualize predictions for multiple images in a grid
        
        Args:
            image_paths: List of image paths
            save_dir: Directory to save visualizations (optional)
            max_images: Maximum number of images to display
        """
        # Limit number of images
        image_paths = image_paths[:max_images]
        
        # Calculate grid size
        n_images = len(image_paths)
        cols = min(4, n_images)
        rows = (n_images + cols - 1) // cols
        
        # Create figure
        fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 4*rows))
        if n_images == 1:
            axes = [axes]
        elif rows == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        # Process each image
        for i, image_path in enumerate(image_paths):
            result = self.predict_single_image(image_path)
            image = Image.open(image_path).convert('RGB')
            
            # Display image with prediction
            axes[i].imshow(image)
            axes[i].set_title(
                f"{os.path.basename(image_path)}\n"
                f"Pred: {result['predicted_label']}\n"
                f"Conf: {result['confidence']:.3f}",
                fontsize=10
            )
            axes[i].axis('off')
        
        # Hide empty subplots
        for i in range(n_images, len(axes)):
            axes[i].axis('off')
        
        plt.tight_layout()
        
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, 'batch_predictions.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Batch visualization saved to: {save_path}")
        else:
            plt.show()
    
    def create_detailed_report(self, image_paths, save_path=None):
        """
        Create a detailed prediction report with visualizations
        
        Args:
            image_paths: List of image paths  
            save_path: Path to save the report (optional)
        """
        results = self.predict_batch(image_paths)
        
        # Create comprehensive figure
        n_images = len(image_paths)
        fig = plt.figure(figsize=(20, 6*n_images))
        
        for i, result in enumerate(results):
            # Load image
            image = Image.open(result['image_path']).convert('RGB')
            
            # Create subplot layout for each image (1 row, 3 columns)
            ax1 = plt.subplot(n_images, 3, i*3 + 1)
            ax2 = plt.subplot(n_images, 3, i*3 + 2)
            ax3 = plt.subplot(n_images, 3, i*3 + 3)
            
            # Original image
            ax1.imshow(image)
            ax1.set_title(f"Original Image\n{os.path.basename(result['image_path'])}")
            ax1.axis('off')
            
            # Probability bars
            probabilities = result['probabilities']
            bars = ax2.bar(range(len(self.class_names)), probabilities)
            ax2.set_xlabel('Classes')
            ax2.set_ylabel('Probability')
            ax2.set_title(f'Class Probabilities\nPredicted: {result["predicted_label"]}')
            ax2.set_xticks(range(len(self.class_names)))
            ax2.set_xticklabels(self.class_names, rotation=45, ha='right')
            bars[result['predicted_class']].set_color('red')
            
            # Top-5 predictions
            top5_indices = np.argsort(probabilities)[::-1][:5]
            top5_labels = [self.class_names[idx] for idx in top5_indices]
            top5_probs = [probabilities[idx] for idx in top5_indices]
            
            ax3.barh(range(5), top5_probs)
            ax3.set_yticks(range(5))
            ax3.set_yticklabels(top5_labels)
            ax3.set_xlabel('Probability')
            ax3.set_title(f'Top-5 Predictions\nConfidence: {result["confidence"]:.4f}')
            ax3.invert_yaxis()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Detailed report saved to: {save_path}")
        else:
            plt.show()
        
        return results


def main():
    parser = argparse.ArgumentParser(description='SparseSwin Model Inference')
    parser.add_argument('--model_path', type=str, required=True, 
                       help='Path to trained model file')
    parser.add_argument('--image_path', type=str, 
                       help='Path to single image for prediction')
    parser.add_argument('--image_dir', type=str,
                       help='Directory containing images for batch prediction')
    parser.add_argument('--evaluate', action='store_true',
                       help='Evaluate on CIFAR-10 test set')
    parser.add_argument('--visualize', action='store_true',
                       help='Create visualization of prediction')
    parser.add_argument('--batch_visualize', action='store_true',
                       help='Create grid visualization for batch predictions')
    parser.add_argument('--detailed_report', action='store_true',
                       help='Create detailed report with comprehensive visualizations')
    parser.add_argument('--save_dir', type=str, default='inference_results',
                       help='Directory to save visualization results')
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cuda', 'cpu'],
                       help='Device to use for inference')
    parser.add_argument('--max_images', type=int, default=16,
                       help='Maximum number of images to process in batch')
    
    args = parser.parse_args()
    
    # Initialize inference
    inference = SparseSwinInference(args.model_path, device=args.device)
    
    if args.evaluate:
        print("Evaluating model on CIFAR-10 test set...")
        results = inference.evaluate_on_cifar10_test()
        print(f"\nOverall Accuracy: {results['overall_accuracy']:.2f}%")
        print(f"Total samples: {results['total_samples']}")
        print(f"Correct predictions: {results['correct_predictions']}")
        print("\nPer-class accuracies:")
        for class_name, accuracy in results['class_accuracies'].items():
            print(f"  {class_name}: {accuracy:.2f}%")
    
    elif args.image_path:
        print(f"Predicting image: {args.image_path}")
        result = inference.predict_single_image(args.image_path)
        print(f"\nPrediction Results:")
        print(f"Predicted Class: {result['predicted_label']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print(f"Top 3 predictions:")
        
        # Get top 3 predictions
        top3_indices = np.argsort(result['probabilities'])[::-1][:3]
        for i, idx in enumerate(top3_indices):
            print(f"  {i+1}. {inference.class_names[idx]}: {result['probabilities'][idx]:.4f}")
        
        if args.visualize:
            save_path = None
            if args.save_dir:
                os.makedirs(args.save_dir, exist_ok=True)
                save_path = os.path.join(args.save_dir, f"single_prediction_{os.path.basename(args.image_path)}.png")
            inference.visualize_prediction(args.image_path, save_path)
    
    elif args.image_dir:
        print(f"Predicting images in directory: {args.image_dir}")
        image_paths = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
            image_paths.extend(glob.glob(os.path.join(args.image_dir, ext)))
        
        if not image_paths:
            print("No images found in directory!")
            return
        
        # Limit number of images
        image_paths = image_paths[:args.max_images]
        print(f"Processing {len(image_paths)} images...")
        
        results = inference.predict_batch(image_paths)
        print(f"\nBatch Prediction Results ({len(results)} images):")
        for result in results:
            print(f"{os.path.basename(result['image_path'])}: {result['predicted_label']} ({result['confidence']:.3f})")
        
        # Create visualizations
        if args.batch_visualize:
            print("\nCreating batch visualization...")
            save_dir = args.save_dir if args.save_dir else None
            inference.visualize_batch_predictions(image_paths, save_dir)
        
        if args.detailed_report:
            print("\nCreating detailed report...")
            save_path = None
            if args.save_dir:
                os.makedirs(args.save_dir, exist_ok=True)
                save_path = os.path.join(args.save_dir, 'detailed_report.png')
            inference.create_detailed_report(image_paths, save_path)
    
    else:
        print("Please specify --image_path, --image_dir, or --evaluate")
        print("\nExample usage:")
        print("  # Evaluate on CIFAR-10 test set")
        print(f"  python {os.path.basename(__file__)} --model_path {args.model_path} --evaluate")
        print("  # Single image prediction with visualization")
        print(f"  python {os.path.basename(__file__)} --model_path {args.model_path} --image_path /path/to/image.jpg --visualize")
        print("  # Batch prediction with grid visualization")
        print(f"  python {os.path.basename(__file__)} --model_path {args.model_path} --image_dir /path/to/images/ --batch_visualize")
        print("  # Detailed report for batch predictions")
        print(f"  python {os.path.basename(__file__)} --model_path {args.model_path} --image_dir /path/to/images/ --detailed_report")


if __name__ == "__main__":
    main() 