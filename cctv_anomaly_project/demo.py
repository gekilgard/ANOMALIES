#!/usr/bin/env python3
"""
Simple demo script for the CCTV Anomaly Detection system
Runs with minimal configuration for testing purposes
"""

import os
import sys
import json
import numpy as np
from PIL import Image
import cv2

# Add project directories to path
sys.path.append('scrapers')
sys.path.append('models')

def create_demo_config():
    """Create a minimal configuration for demo purposes"""
    demo_config = {
        "data_dir": "demo_data",
        "models_dir": "demo_models",
        "output_dir": "demo_output",
        "scraping": {
            "max_frames": 10,
            "sources": []
        },
        "generation": {
            "num_images": 20,
            "batch_size": 4,
            "epochs": 2  # Very few epochs for quick demo
        },
        "detection": {
            "batch_size": 4,
            "epochs": 2,  # Very few epochs for quick demo
            "threshold": 0.5
        }
    }
    
    with open('demo_config.json', 'w') as f:
        json.dump(demo_config, f, indent=2)
    
    return 'demo_config.json'

def create_sample_cctv_image():
    """Create a single sample CCTV image for testing"""
    # Create a simple synthetic CCTV image
    img = np.ones((480, 640, 3), dtype=np.uint8) * 50  # Dark gray background
    
    # Add a floor
    img[350:, :] = [80, 80, 80]
    
    # Add walls
    img[:, :50] = [60, 60, 60]
    img[:, 590:] = [60, 60, 60]
    
    # Add some "people" (simple shapes)
    # Person 1
    cv2.rectangle(img, (200, 250), (250, 350), (150, 100, 50), -1)
    cv2.ellipse(img, (225, 240), (25, 30), 0, 0, 360, (200, 150, 100), -1)
    
    # Person 2
    cv2.rectangle(img, (400, 280), (440, 360), (50, 100, 150), -1)
    cv2.ellipse(img, (420, 270), (20, 25), 0, 0, 360, (100, 150, 200), -1)
    
    # Add some surveillance camera artifacts
    # Timestamp
    cv2.putText(img, "2024-01-15 14:23:45", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Camera ID
    cv2.putText(img, "CAM-03", (550, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Add some noise
    noise = np.random.normal(0, 10, img.shape).astype(np.uint8)
    img = cv2.add(img, noise)
    
    return img

def run_demo():
    """Run a simple demonstration of the system"""
    print("="*60)
    print("CCTV Anomaly Detection System - Demo")
    print("="*60)
    
    # Create demo configuration
    print("\n1. Creating demo configuration...")
    config_path = create_demo_config()
    print(f"   ✓ Created {config_path}")
    
    # Create demo directories
    print("\n2. Setting up demo directories...")
    dirs = ['demo_data/raw/frames', 'demo_data/raw/metadata', 
            'demo_data/generated', 'demo_models', 
            'demo_output/visualizations', 'demo_output/reports']
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print("   ✓ Directories created")
    
    # Create sample CCTV images
    print("\n3. Creating sample CCTV images...")
    for i in range(5):
        img = create_sample_cctv_image()
        filename = f"demo_cctv_{i:04d}.jpg"
        filepath = os.path.join('demo_data/raw/frames', filename)
        cv2.imwrite(filepath, img)
        
        # Create metadata
        metadata = {
            "filename": filename,
            "source": "demo",
            "timestamp": "2024-01-15 14:23:45",
            "has_people": True,
            "resolution": "640x480"
        }
        metadata_path = os.path.join('demo_data/raw/metadata', f"{filename}.json")
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
    
    print(f"   ✓ Created 5 sample CCTV images")
    
    # Import and run pipeline
    print("\n4. Running the anomaly detection pipeline...")
    print("   Note: This is a minimal demo with very few training epochs")
    print("   For real results, use the full pipeline with proper configuration")
    
    try:
        from main_pipeline import CCTVAnomalyPipeline
        
        # Initialize pipeline
        pipeline = CCTVAnomalyPipeline(config_path=config_path)
        
        # Run only generation and detection phases for demo
        print("\n   Running Phase 2: Generate Grotesque Images...")
        pipeline.phase2_generate_grotesque()
        
        print("\n   Running Phase 3: Train Anomaly Detector...")
        pipeline.phase3_train_anomaly_detector()
        
        print("\n   Running Phase 4: Analysis and Reporting...")
        pipeline.phase4_analyze_and_report()
        
        print("\n✓ Demo completed successfully!")
        print(f"\nCheck the following directories for results:")
        print(f"  - Generated images: demo_data/generated/")
        print(f"  - Visualizations: demo_output/visualizations/")
        print(f"  - Reports: demo_output/reports/")
        
    except Exception as e:
        print(f"\n✗ Demo failed with error: {e}")
        print("\nMake sure all dependencies are installed:")
        print("  pip install -r requirements.txt")
    
    # Cleanup
    print("\n5. Demo complete. To run the full pipeline:")
    print("   python main_pipeline.py --config config.json")
    print("="*60)

if __name__ == "__main__":
    run_demo()