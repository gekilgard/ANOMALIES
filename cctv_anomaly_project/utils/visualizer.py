import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import cv2
from typing import List, Dict, Optional

class AnomalyVisualizer:
    """Utility class for visualizing anomaly detection results"""
    
    def __init__(self, output_dir: str = "output/visualizations"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Set style
        plt.style.use('dark_background')
        sns.set_palette("husl")
    
    def create_comparison_grid(self, 
                             real_images: List[str], 
                             generated_images: List[str],
                             save_path: Optional[str] = None):
        """Create a grid comparing real vs generated images"""
        n_samples = min(len(real_images), len(generated_images), 5)
        
        fig, axes = plt.subplots(2, n_samples, figsize=(15, 6))
        fig.suptitle('Real CCTV vs AI-Generated Grotesque Images', fontsize=16)
        
        for i in range(n_samples):
            # Real images
            real_img = cv2.imread(real_images[i])
            real_img = cv2.cvtColor(real_img, cv2.COLOR_BGR2RGB)
            axes[0, i].imshow(real_img)
            axes[0, i].set_title(f'Real {i+1}')
            axes[0, i].axis('off')
            
            # Generated images
            gen_img = cv2.imread(generated_images[i])
            gen_img = cv2.cvtColor(gen_img, cv2.COLOR_BGR2RGB)
            axes[1, i].imshow(gen_img)
            axes[1, i].set_title(f'Generated {i+1}')
            axes[1, i].axis('off')
        
        axes[0, 0].set_ylabel('Real CCTV', fontsize=12)
        axes[1, 0].set_ylabel('AI Generated', fontsize=12)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            save_path = os.path.join(self.output_dir, 'comparison_grid.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.close()
        return save_path
    
    def plot_anomaly_distribution(self, report_path: str, save_path: Optional[str] = None):
        """Plot distribution of anomaly scores from a report"""
        with open(report_path, 'r') as f:
            report = json.load(f)
        
        # Extract anomaly scores
        results = report.get('detailed_results', [])
        if not results:
            print("No results found in report")
            return
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Anomaly Detection Analysis', fontsize=16)
        
        # 1. Overall anomaly score distribution
        anomaly_scores = [r['overall_anomaly_score'] for r in results]
        axes[0, 0].hist(anomaly_scores, bins=20, alpha=0.7, color='cyan', edgecolor='white')
        axes[0, 0].set_xlabel('Overall Anomaly Score')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('Distribution of Overall Anomaly Scores')
        axes[0, 0].axvline(np.mean(anomaly_scores), color='red', linestyle='--', 
                          label=f'Mean: {np.mean(anomaly_scores):.3f}')
        axes[0, 0].legend()
        
        # 2. AI artifact probability distribution
        artifact_probs = [r['ai_artifact_probability'] for r in results]
        axes[0, 1].hist(artifact_probs, bins=20, alpha=0.7, color='magenta', edgecolor='white')
        axes[0, 1].set_xlabel('AI Artifact Probability')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('Distribution of AI Artifact Probabilities')
        axes[0, 1].axvline(0.5, color='yellow', linestyle='--', label='Threshold: 0.5')
        axes[0, 1].legend()
        
        # 3. Pattern-wise anomaly scores
        pattern_stats = report.get('anomaly_pattern_statistics', {})
        if pattern_stats:
            patterns = list(pattern_stats.keys())
            means = [pattern_stats[p]['mean'] for p in patterns]
            stds = [pattern_stats[p]['std'] for p in patterns]
            
            x = np.arange(len(patterns))
            axes[1, 0].bar(x, means, yerr=stds, alpha=0.7, capsize=5)
            axes[1, 0].set_xticks(x)
            axes[1, 0].set_xticklabels(patterns, rotation=45, ha='right')
            axes[1, 0].set_ylabel('Mean Score')
            axes[1, 0].set_title('Anomaly Pattern Scores')
        
        # 4. Anomaly detection results
        n_anomalous = sum(1 for r in results if r['is_anomalous'])
        n_normal = len(results) - n_anomalous
        
        axes[1, 1].pie([n_normal, n_anomalous], 
                      labels=['Normal', 'Anomalous'],
                      colors=['green', 'red'],
                      autopct='%1.1f%%',
                      startangle=90)
        axes[1, 1].set_title('Detection Results')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            save_path = os.path.join(self.output_dir, 'anomaly_distribution.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.close()
        return save_path
    
    def create_artifact_heatmap(self, image_path: str, anomaly_scores: Dict[str, float],
                               save_path: Optional[str] = None):
        """Create a heatmap visualization of detected artifacts"""
        # Load image
        img = cv2.imread(image_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Create figure
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(img_rgb)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Create synthetic heatmap based on anomaly scores
        h, w = img_rgb.shape[:2]
        heatmap = np.zeros((h, w))
        
        # Add different patterns based on scores
        if anomaly_scores.get('glitch_lines', 0) > 0.1:
            # Add horizontal lines
            for y in np.random.choice(range(h), size=int(h * 0.1)):
                heatmap[y:y+3, :] = anomaly_scores['glitch_lines']
        
        if anomaly_scores.get('color_aberration', 0) > 0.1:
            # Add color shift regions
            mask = np.random.random((h, w)) < 0.2
            heatmap[mask] += anomaly_scores['color_aberration']
        
        if anomaly_scores.get('unnatural_edges', 0) > 0.1:
            # Detect and highlight edges
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            heatmap[edges > 0] += anomaly_scores['unnatural_edges']
        
        # Normalize heatmap
        heatmap = np.clip(heatmap, 0, 1)
        
        # Display heatmap
        im = axes[1].imshow(heatmap, cmap='hot', alpha=0.8)
        axes[1].set_title('Anomaly Heatmap')
        axes[1].axis('off')
        plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
        
        # Overlay
        axes[2].imshow(img_rgb)
        axes[2].imshow(heatmap, cmap='hot', alpha=0.5)
        axes[2].set_title('Overlay')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            save_path = os.path.join(self.output_dir, 'artifact_heatmap.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.close()
        return save_path
    
    def create_summary_report_visual(self, report_path: str, save_path: Optional[str] = None):
        """Create a visual summary of the anomaly detection report"""
        with open(report_path, 'r') as f:
            report = json.load(f)
        
        fig = plt.figure(figsize=(12, 8))
        fig.suptitle('CCTV Anomaly Detection - Summary Report', fontsize=20, y=0.98)
        
        # Create grid
        gs = fig.add_gridspec(3, 3, hspace=0.4, wspace=0.3)
        
        # Summary statistics
        ax1 = fig.add_subplot(gs[0, :])
        summary = report['summary']
        summary_text = (
            f"Total Images Analyzed: {summary['total_images_analyzed']}\n"
            f"Anomalous Images: {summary['anomalous_images']} "
            f"({summary['anomalous_images']/summary['total_images_analyzed']*100:.1f}%)\n"
            f"Average Anomaly Score: {summary['average_anomaly_score']:.3f}\n"
            f"Average AI Artifact Probability: {summary['average_ai_artifact_probability']:.2%}"
        )
        ax1.text(0.5, 0.5, summary_text, ha='center', va='center', 
                fontsize=14, bbox=dict(boxstyle="round,pad=0.5", facecolor="gray", alpha=0.3))
        ax1.axis('off')
        
        # Pattern statistics
        ax2 = fig.add_subplot(gs[1, :2])
        pattern_stats = report.get('anomaly_pattern_statistics', {})
        if pattern_stats:
            patterns = list(pattern_stats.keys())
            means = [pattern_stats[p]['mean'] for p in patterns]
            
            bars = ax2.bar(patterns, means, color=plt.cm.viridis(np.linspace(0, 1, len(patterns))))
            ax2.set_xlabel('Anomaly Pattern')
            ax2.set_ylabel('Mean Score')
            ax2.set_title('Average Anomaly Pattern Scores')
            ax2.set_xticklabels(patterns, rotation=45, ha='right')
            
            # Add value labels on bars
            for bar, mean in zip(bars, means):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                        f'{mean:.3f}', ha='center', va='bottom')
        
        # Detection pie chart
        ax3 = fig.add_subplot(gs[1, 2])
        n_anomalous = summary['anomalous_images']
        n_normal = summary['total_images_analyzed'] - n_anomalous
        
        wedges, texts, autotexts = ax3.pie([n_normal, n_anomalous], 
                                           labels=['Normal', 'Anomalous'],
                                           colors=['#2ecc71', '#e74c3c'],
                                           autopct='%1.0f%%',
                                           startangle=90,
                                           textprops={'fontsize': 12})
        ax3.set_title('Detection Results')
        
        # Timestamp and metadata
        ax4 = fig.add_subplot(gs[2, :])
        metadata_text = (
            f"Report Generated: {report['timestamp']}\n"
            f"Project: {report['project']}"
        )
        ax4.text(0.5, 0.5, metadata_text, ha='center', va='center', 
                fontsize=10, style='italic', alpha=0.7)
        ax4.axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='black')
        else:
            save_path = os.path.join(self.output_dir, 'summary_report_visual.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='black')
        
        plt.close()
        return save_path

if __name__ == "__main__":
    # Example usage
    visualizer = AnomalyVisualizer()
    
    # Create sample visualizations
    print("Anomaly Visualizer utility ready.")
    print("Use the following methods:")
    print("  - create_comparison_grid(): Compare real vs generated images")
    print("  - plot_anomaly_distribution(): Plot anomaly score distributions")
    print("  - create_artifact_heatmap(): Create heatmap of detected artifacts")
    print("  - create_summary_report_visual(): Create visual summary of report")