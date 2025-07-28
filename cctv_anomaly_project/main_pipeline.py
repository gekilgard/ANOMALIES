import os
import sys
import argparse
import json
import logging
from datetime import datetime
import numpy as np
from tqdm import tqdm

# Add project directories to path
sys.path.append('scrapers')
sys.path.append('models')
sys.path.append('utils')

from scrapers.cctv_scraper import CCTVScraper
from models.grotesque_generator import GrotesqueGenerator
from models.anomaly_detector import AnomalyDetectionSystem

class CCTVAnomalyPipeline:
    """Main pipeline for the CCTV anomaly detection project"""
    
    def __init__(self, config_path: str = None):
        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('pipeline.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        
        # Load configuration
        self.config = self.load_config(config_path)
        
        # Initialize components
        self.scraper = None
        self.generator = None
        self.detector = None
        
        # Create directories
        self.setup_directories()
    
    def load_config(self, config_path: str) -> dict:
        """Load pipeline configuration"""
        default_config = {
            "data_dir": "data",
            "models_dir": "models",
            "output_dir": "output",
            "scraping": {
                "max_frames": 1000,
                "sources": []
            },
            "generation": {
                "num_images": 500,
                "batch_size": 16,
                "epochs": 50
            },
            "detection": {
                "batch_size": 32,
                "epochs": 30,
                "threshold": 0.5
            }
        }
        
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r') as f:
                user_config = json.load(f)
                default_config.update(user_config)
        
        return default_config
    
    def setup_directories(self):
        """Create necessary directories"""
        dirs = [
            self.config['data_dir'],
            os.path.join(self.config['data_dir'], 'raw'),
            os.path.join(self.config['data_dir'], 'processed'),
            os.path.join(self.config['data_dir'], 'generated'),
            self.config['models_dir'],
            self.config['output_dir'],
            os.path.join(self.config['output_dir'], 'visualizations'),
            os.path.join(self.config['output_dir'], 'reports')
        ]
        
        for dir_path in dirs:
            os.makedirs(dir_path, exist_ok=True)
    
    def phase1_data_collection(self):
        """Phase 1: Collect CCTV footage"""
        self.logger.info("Starting Phase 1: Data Collection")
        
        self.scraper = CCTVScraper(output_dir=os.path.join(self.config['data_dir'], 'raw'))
        
        # Note: You'll need to add actual public feed URLs
        # For demonstration, we'll create some sample data
        self.logger.warning("No public feeds configured. Creating sample data for demonstration.")
        
        # Create sample images for demonstration
        self._create_sample_data()
        
        self.logger.info("Phase 1 complete: Data collection finished")
    
    def _create_sample_data(self):
        """Create sample data for demonstration purposes"""
        import cv2
        
        sample_dir = os.path.join(self.config['data_dir'], 'raw', 'frames')
        os.makedirs(sample_dir, exist_ok=True)
        
        # Generate some sample images
        for i in range(20):
            # Create a simple synthetic "CCTV" image
            img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            
            # Add some structure to make it look more realistic
            # Add a "floor"
            img[300:, :] = [100, 100, 100]
            
            # Add some "people" (simple rectangles)
            num_people = np.random.randint(1, 4)
            for _ in range(num_people):
                x = np.random.randint(50, 590)
                y = np.random.randint(150, 280)
                w = np.random.randint(30, 60)
                h = np.random.randint(80, 120)
                color = (np.random.randint(0, 255), np.random.randint(0, 255), np.random.randint(0, 255))
                cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)
            
            # Add timestamp
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(img, timestamp, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Save image
            filename = f"sample_cctv_{i:04d}.jpg"
            cv2.imwrite(os.path.join(sample_dir, filename), img)
            
            # Create metadata
            metadata = {
                "filename": filename,
                "source": "synthetic",
                "timestamp": timestamp,
                "has_people": True,
                "resolution": "640x480"
            }
            
            metadata_file = os.path.join(self.config['data_dir'], 'raw', 'metadata', f"{filename}.json")
            os.makedirs(os.path.dirname(metadata_file), exist_ok=True)
            with open(metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2)
        
        self.logger.info(f"Created {20} sample images for demonstration")
    
    def phase2_generate_grotesque(self):
        """Phase 2: Generate grotesque/uncanny images"""
        self.logger.info("Starting Phase 2: Grotesque Image Generation")
        
        self.generator = GrotesqueGenerator()
        
        # Train the generator
        self.logger.info("Training grotesque generator...")
        self.generator.train(
            data_dir=os.path.join(self.config['data_dir'], 'raw'),
            epochs=self.config['generation']['epochs'],
            batch_size=self.config['generation']['batch_size']
        )
        
        # Generate grotesque images
        self.logger.info("Generating grotesque images...")
        num_batches = self.config['generation']['num_images'] // 10
        
        for batch_idx in tqdm(range(num_batches), desc="Generating batches"):
            grotesque_images = self.generator.generate_grotesque_batch(10)
            
            for i, img in enumerate(grotesque_images):
                img_idx = batch_idx * 10 + i
                filename = f"grotesque_{img_idx:04d}.png"
                filepath = os.path.join(self.config['data_dir'], 'generated', filename)
                
                # Save image
                from PIL import Image
                Image.fromarray(img).save(filepath)
        
        self.logger.info(f"Phase 2 complete: Generated {self.config['generation']['num_images']} grotesque images")
    
    def phase3_train_anomaly_detector(self):
        """Phase 3: Train anomaly detection system"""
        self.logger.info("Starting Phase 3: Anomaly Detection Training")
        
        self.detector = AnomalyDetectionSystem()
        
        # Download YOLOv8 model if needed
        self.logger.info("Initializing object detection model...")
        
        # Train artifact detector
        self.logger.info("Training artifact detector...")
        self.detector.train_artifact_detector(
            real_dir=os.path.join(self.config['data_dir'], 'raw'),
            generated_dir=os.path.join(self.config['data_dir'], 'generated'),
            epochs=self.config['detection']['epochs'],
            batch_size=self.config['detection']['batch_size']
        )
        
        self.logger.info("Phase 3 complete: Anomaly detector trained")
    
    def phase4_analyze_and_report(self):
        """Phase 4: Analyze results and generate reports"""
        self.logger.info("Starting Phase 4: Analysis and Reporting")
        
        if not self.detector:
            self.detector = AnomalyDetectionSystem()
        
        # Analyze generated images
        results = []
        generated_dir = os.path.join(self.config['data_dir'], 'generated')
        
        if os.path.exists(generated_dir):
            image_files = [f for f in os.listdir(generated_dir) if f.endswith(('.png', '.jpg'))]
            
            self.logger.info(f"Analyzing {len(image_files)} generated images...")
            
            for img_file in tqdm(image_files[:10], desc="Analyzing images"):  # Analyze first 10 for demo
                img_path = os.path.join(generated_dir, img_file)
                
                try:
                    # Analyze image
                    analysis = self.detector.analyze_image(img_path)
                    results.append(analysis)
                    
                    # Create visualization
                    viz_path = os.path.join(self.config['output_dir'], 'visualizations', f"viz_{img_file}")
                    self.detector.visualize_anomalies(img_path, viz_path)
                    
                except Exception as e:
                    self.logger.error(f"Error analyzing {img_file}: {e}")
        
        # Generate report
        self.generate_report(results)
        
        self.logger.info("Phase 4 complete: Analysis and reporting finished")
    
    def generate_report(self, results: list):
        """Generate final report"""
        report = {
            "project": "CCTV Anomaly Detection with AI Artifacts",
            "timestamp": datetime.now().isoformat(),
            "summary": {
                "total_images_analyzed": len(results),
                "anomalous_images": sum(1 for r in results if r.get('is_anomalous', False)),
                "average_anomaly_score": np.mean([r.get('overall_anomaly_score', 0) for r in results]),
                "average_ai_artifact_probability": np.mean([r.get('ai_artifact_probability', 0) for r in results])
            },
            "anomaly_pattern_statistics": {},
            "detailed_results": results
        }
        
        # Calculate pattern statistics
        if results:
            pattern_names = list(results[0].get('anomaly_scores', {}).keys())
            for pattern in pattern_names:
                scores = [r.get('anomaly_scores', {}).get(pattern, 0) for r in results]
                report['anomaly_pattern_statistics'][pattern] = {
                    'mean': float(np.mean(scores)),
                    'std': float(np.std(scores)),
                    'max': float(np.max(scores)),
                    'min': float(np.min(scores))
                }
        
        # Save report
        report_path = os.path.join(self.config['output_dir'], 'reports', 
                                  f"anomaly_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        self.logger.info(f"Report saved to: {report_path}")
        
        # Print summary
        print("\n" + "="*50)
        print("ANOMALY DETECTION REPORT SUMMARY")
        print("="*50)
        print(f"Total Images Analyzed: {report['summary']['total_images_analyzed']}")
        print(f"Anomalous Images Found: {report['summary']['anomalous_images']}")
        print(f"Average Anomaly Score: {report['summary']['average_anomaly_score']:.3f}")
        print(f"Average AI Artifact Probability: {report['summary']['average_ai_artifact_probability']:.2%}")
        print("="*50)
    
    def run_full_pipeline(self):
        """Run the complete pipeline"""
        self.logger.info("Starting full CCTV Anomaly Detection Pipeline")
        
        try:
            # Phase 1: Data Collection
            self.phase1_data_collection()
            
            # Phase 2: Generate Grotesque Images
            self.phase2_generate_grotesque()
            
            # Phase 3: Train Anomaly Detector
            self.phase3_train_anomaly_detector()
            
            # Phase 4: Analyze and Report
            self.phase4_analyze_and_report()
            
            self.logger.info("Pipeline completed successfully!")
            
        except Exception as e:
            self.logger.error(f"Pipeline failed: {e}")
            raise

def main():
    parser = argparse.ArgumentParser(description="CCTV Anomaly Detection Pipeline")
    parser.add_argument('--config', type=str, help='Path to configuration file')
    parser.add_argument('--phase', type=str, choices=['all', '1', '2', '3', '4'], 
                       default='all', help='Which phase to run')
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = CCTVAnomalyPipeline(config_path=args.config)
    
    # Run requested phase(s)
    if args.phase == 'all':
        pipeline.run_full_pipeline()
    elif args.phase == '1':
        pipeline.phase1_data_collection()
    elif args.phase == '2':
        pipeline.phase2_generate_grotesque()
    elif args.phase == '3':
        pipeline.phase3_train_anomaly_detector()
    elif args.phase == '4':
        pipeline.phase4_analyze_and_report()

if __name__ == "__main__":
    main()