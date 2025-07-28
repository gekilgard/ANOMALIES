import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import os
import json
from typing import List, Dict, Tuple, Optional
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

class AnomalyDataset(Dataset):
    """Dataset for training anomaly detection on AI artifacts"""
    
    def __init__(self, real_dir: str, generated_dir: str, transform=None):
        self.transform = transform
        
        # Load real CCTV images
        self.real_images = []
        if os.path.exists(os.path.join(real_dir, "frames")):
            real_path = os.path.join(real_dir, "frames")
            self.real_images = [(os.path.join(real_path, f), 0) 
                               for f in os.listdir(real_path) 
                               if f.endswith(('.jpg', '.png', '.jpeg'))]
        
        # Load AI-generated grotesque images
        self.generated_images = []
        if os.path.exists(generated_dir):
            self.generated_images = [(os.path.join(generated_dir, f), 1) 
                                    for f in os.listdir(generated_dir) 
                                    if f.endswith(('.jpg', '.png', '.jpeg'))]
        
        # Combine datasets
        self.all_images = self.real_images + self.generated_images
        
    def __len__(self):
        return len(self.all_images)
    
    def __getitem__(self, idx):
        img_path, label = self.all_images[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

class ArtifactDetector(nn.Module):
    """Neural network for detecting AI artifacts in images"""
    
    def __init__(self, num_classes=2):
        super().__init__()
        
        # Feature extraction layers
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Block 2
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Block 3
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Block 4 - Artifact detection layers
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        
        # Attention mechanism for artifact detection
        self.attention = nn.Sequential(
            nn.Conv2d(512, 256, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 1, 1),
            nn.Sigmoid()
        )
        
        # Global average pooling
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, num_classes)
        )
    
    def forward(self, x):
        # Extract features
        features = self.features(x)
        
        # Apply attention
        attention_weights = self.attention(features)
        features = features * attention_weights
        
        # Pool and classify
        x = self.avgpool(features)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        
        return x, attention_weights

class AnomalyDetectionSystem:
    """Complete system for detecting AI anomalies in security footage"""
    
    def __init__(self, device='cuda'):
        self.device = device if torch.cuda.is_available() else 'cpu'
        
        # Initialize YOLO for object detection
        self.yolo = YOLO('yolov8n.pt')  # Using YOLOv8 nano for speed
        
        # Initialize artifact detector
        self.artifact_detector = ArtifactDetector().to(self.device)
        
        # Initialize anomaly patterns
        self.anomaly_patterns = {
            'glitch_lines': self.detect_glitch_lines,
            'color_aberration': self.detect_color_aberration,
            'unnatural_edges': self.detect_unnatural_edges,
            'texture_artifacts': self.detect_texture_artifacts,
            'temporal_inconsistency': self.detect_temporal_inconsistency
        }
    
    def detect_glitch_lines(self, image: np.ndarray) -> float:
        """Detect horizontal/vertical glitch lines common in AI artifacts"""
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Detect horizontal lines
        horizontal_kernel = np.ones((1, 50), np.uint8)
        horizontal_lines = cv2.morphologyEx(gray, cv2.MORPH_OPEN, horizontal_kernel)
        
        # Detect vertical lines
        vertical_kernel = np.ones((50, 1), np.uint8)
        vertical_lines = cv2.morphologyEx(gray, cv2.MORPH_OPEN, vertical_kernel)
        
        # Calculate glitch score
        glitch_score = (np.sum(horizontal_lines > 200) + np.sum(vertical_lines > 200)) / gray.size
        
        return glitch_score
    
    def detect_color_aberration(self, image: np.ndarray) -> float:
        """Detect unnatural color shifts and aberrations"""
        # Split channels
        b, g, r = cv2.split(image)
        
        # Calculate channel differences
        rg_diff = np.abs(r.astype(float) - g.astype(float))
        rb_diff = np.abs(r.astype(float) - b.astype(float))
        gb_diff = np.abs(g.astype(float) - b.astype(float))
        
        # Look for extreme differences
        aberration_score = (np.sum(rg_diff > 100) + np.sum(rb_diff > 100) + 
                           np.sum(gb_diff > 100)) / (3 * image.shape[0] * image.shape[1])
        
        return aberration_score
    
    def detect_unnatural_edges(self, image: np.ndarray) -> float:
        """Detect unnaturally sharp or distorted edges"""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Apply Canny edge detection
        edges = cv2.Canny(gray, 50, 150)
        
        # Calculate edge density
        edge_density = np.sum(edges > 0) / edges.size
        
        # Detect irregular patterns
        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(edges, kernel, iterations=1)
        irregular = cv2.bitwise_xor(edges, dilated)
        
        irregularity_score = np.sum(irregular > 0) / irregular.size
        
        return edge_density * irregularity_score * 10
    
    def detect_texture_artifacts(self, image: np.ndarray) -> float:
        """Detect unnatural textures and patterns"""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Calculate texture features using Gabor filters
        ksize = 31
        sigma = 4.0
        theta = np.pi / 4
        lambd = 10.0
        gamma = 0.5
        
        kernel = cv2.getGaborKernel((ksize, ksize), sigma, theta, lambd, gamma, 0)
        filtered = cv2.filter2D(gray, cv2.CV_32F, kernel)
        
        # Calculate texture irregularity
        texture_std = np.std(filtered)
        texture_mean = np.mean(np.abs(filtered))
        
        artifact_score = texture_std / (texture_mean + 1e-6)
        
        return min(artifact_score, 1.0)
    
    def detect_temporal_inconsistency(self, image: np.ndarray) -> float:
        """Detect temporal inconsistencies (placeholder for video analysis)"""
        # This would analyze frame sequences in real implementation
        # For now, return a random score for demonstration
        return np.random.random() * 0.3
    
    def analyze_image(self, image_path: str) -> Dict:
        """Comprehensive analysis of an image for AI anomalies"""
        # Load image
        image = cv2.imread(image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Run YOLO detection
        yolo_results = self.yolo(image_path)
        
        # Extract detected objects
        detected_objects = []
        for r in yolo_results:
            boxes = r.boxes
            if boxes is not None:
                for box in boxes:
                    detected_objects.append({
                        'class': r.names[int(box.cls)],
                        'confidence': float(box.conf),
                        'bbox': box.xyxy[0].tolist()
                    })
        
        # Detect anomaly patterns
        anomaly_scores = {}
        for pattern_name, detect_func in self.anomaly_patterns.items():
            anomaly_scores[pattern_name] = detect_func(image_rgb)
        
        # Run artifact detector
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        image_tensor = transform(image_rgb).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            artifact_pred, attention_map = self.artifact_detector(image_tensor)
            artifact_prob = F.softmax(artifact_pred, dim=1)[0, 1].item()
        
        # Compile results
        results = {
            'image_path': image_path,
            'detected_objects': detected_objects,
            'anomaly_scores': anomaly_scores,
            'overall_anomaly_score': np.mean(list(anomaly_scores.values())),
            'ai_artifact_probability': artifact_prob,
            'is_anomalous': artifact_prob > 0.5 or np.mean(list(anomaly_scores.values())) > 0.3
        }
        
        return results
    
    def train_artifact_detector(self, real_dir: str, generated_dir: str, 
                              epochs: int = 50, batch_size: int = 32):
        """Train the artifact detection model"""
        # Data preparation
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        dataset = AnomalyDataset(real_dir, generated_dir, transform=transform)
        
        # Split dataset
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
        
        # Training setup
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.artifact_detector.parameters(), lr=1e-4)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
        
        # Training loop
        best_val_acc = 0
        for epoch in range(epochs):
            # Train
            self.artifact_detector.train()
            train_loss = 0
            train_correct = 0
            
            for images, labels in train_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                optimizer.zero_grad()
                outputs, _ = self.artifact_detector(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_correct += (predicted == labels).sum().item()
            
            # Validate
            self.artifact_detector.eval()
            val_loss = 0
            val_correct = 0
            
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(self.device), labels.to(self.device)
                    outputs, _ = self.artifact_detector(images)
                    loss = criterion(outputs, labels)
                    
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    val_correct += (predicted == labels).sum().item()
            
            # Calculate metrics
            train_acc = train_correct / len(train_dataset)
            val_acc = val_correct / len(val_dataset)
            
            print(f"Epoch [{epoch+1}/{epochs}], "
                  f"Train Loss: {train_loss/len(train_loader):.4f}, "
                  f"Train Acc: {train_acc:.4f}, "
                  f"Val Loss: {val_loss/len(val_loader):.4f}, "
                  f"Val Acc: {val_acc:.4f}")
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(self.artifact_detector.state_dict(), 
                          '../models/artifact_detector_best.pth')
            
            scheduler.step()
        
        print(f"Training complete. Best validation accuracy: {best_val_acc:.4f}")
    
    def visualize_anomalies(self, image_path: str, save_path: str = None):
        """Visualize detected anomalies and attention maps"""
        results = self.analyze_image(image_path)
        
        # Load image
        image = cv2.imread(image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Create visualization
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Original image
        axes[0, 0].imshow(image_rgb)
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')
        
        # Object detection
        ax_objects = axes[0, 1]
        ax_objects.imshow(image_rgb)
        for obj in results['detected_objects']:
            bbox = obj['bbox']
            rect = plt.Rectangle((bbox[0], bbox[1]), 
                               bbox[2] - bbox[0], 
                               bbox[3] - bbox[1],
                               fill=False, color='red', linewidth=2)
            ax_objects.add_patch(rect)
            ax_objects.text(bbox[0], bbox[1] - 5, 
                          f"{obj['class']} ({obj['confidence']:.2f})",
                          color='red', fontsize=8, weight='bold')
        ax_objects.set_title('Detected Objects')
        ax_objects.axis('off')
        
        # Anomaly scores heatmap
        ax_scores = axes[0, 2]
        scores_data = list(results['anomaly_scores'].values())
        scores_labels = list(results['anomaly_scores'].keys())
        ax_scores.bar(range(len(scores_data)), scores_data)
        ax_scores.set_xticks(range(len(scores_data)))
        ax_scores.set_xticklabels(scores_labels, rotation=45, ha='right')
        ax_scores.set_ylabel('Score')
        ax_scores.set_title('Anomaly Pattern Scores')
        
        # Edge detection visualization
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        axes[1, 0].imshow(edges, cmap='gray')
        axes[1, 0].set_title('Edge Detection')
        axes[1, 0].axis('off')
        
        # Color channel analysis
        axes[1, 1].hist([image_rgb[:,:,0].ravel(), 
                        image_rgb[:,:,1].ravel(), 
                        image_rgb[:,:,2].ravel()],
                       bins=50, color=['red', 'green', 'blue'], 
                       alpha=0.7, label=['R', 'G', 'B'])
        axes[1, 1].set_xlabel('Pixel Value')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].set_title('Color Distribution')
        axes[1, 1].legend()
        
        # Summary
        ax_summary = axes[1, 2]
        ax_summary.text(0.1, 0.8, f"AI Artifact Probability: {results['ai_artifact_probability']:.2%}", 
                       fontsize=12, weight='bold')
        ax_summary.text(0.1, 0.6, f"Overall Anomaly Score: {results['overall_anomaly_score']:.3f}", 
                       fontsize=12)
        ax_summary.text(0.1, 0.4, f"Is Anomalous: {'Yes' if results['is_anomalous'] else 'No'}", 
                       fontsize=12, 
                       color='red' if results['is_anomalous'] else 'green',
                       weight='bold')
        ax_summary.set_xlim(0, 1)
        ax_summary.set_ylim(0, 1)
        ax_summary.axis('off')
        ax_summary.set_title('Analysis Summary')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()
        
        return results

if __name__ == "__main__":
    # Initialize system
    detector = AnomalyDetectionSystem()
    
    # Train artifact detector
    detector.train_artifact_detector("../data/raw", "../data/generated", epochs=30)
    
    # Analyze a sample image
    # results = detector.analyze_image("../data/generated/grotesque_0001.png")
    # print(json.dumps(results, indent=2))