# CCTV Anomaly Detection with AI Artifacts

This project implements a system that:
1. Scrapes public CCTV footage
2. Generates grotesque/uncanny images using neural networks
3. Trains a security model to detect AI-generated anomalies and artifacts

## Overview

The system explores the intersection of surveillance technology and AI-generated imagery by creating a pipeline that:
- Collects publicly available CCTV footage
- Uses a Variational Autoencoder (VAE) to generate distorted, uncanny versions of surveillance imagery
- Trains an anomaly detection system to identify AI artifacts in security footage
- Provides comprehensive analysis and visualization of detected anomalies

## Architecture

### Components

1. **CCTV Scraper** (`scrapers/cctv_scraper.py`)
   - Collects public CCTV footage from various sources
   - Implements ethical scraping with robots.txt compliance
   - Filters frames containing people using HOG detection

2. **Grotesque Generator** (`models/grotesque_generator.py`)
   - VAE-based neural network for generating uncanny images
   - Custom loss functions for creating distortions
   - Artifact injection mechanisms (glitch lines, color aberrations)

3. **Anomaly Detector** (`models/anomaly_detector.py`)
   - Combines YOLOv8 object detection with custom artifact detection
   - Multiple anomaly pattern detectors
   - Attention-based neural network for AI artifact classification

4. **Main Pipeline** (`main_pipeline.py`)
   - Orchestrates the entire process
   - Configurable via JSON
   - Generates comprehensive reports and visualizations

## Installation

1. Clone the repository:
```bash
cd /workspace/cctv_anomaly_project
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download YOLOv8 weights (will be done automatically on first run)

## Usage

### Running the Full Pipeline

```bash
python main_pipeline.py --config config.json
```

### Running Individual Phases

```bash
# Phase 1: Data Collection
python main_pipeline.py --phase 1

# Phase 2: Generate Grotesque Images
python main_pipeline.py --phase 2

# Phase 3: Train Anomaly Detector
python main_pipeline.py --phase 3

# Phase 4: Analysis and Reporting
python main_pipeline.py --phase 4
```

### Configuration

Edit `config.json` to customize:
- Data directories
- Scraping sources and parameters
- Generation parameters (epochs, batch size, distortion weights)
- Detection thresholds and model settings
- Visualization options

## Project Structure

```
cctv_anomaly_project/
├── scrapers/
│   └── cctv_scraper.py       # Web scraping module
├── models/
│   ├── grotesque_generator.py # VAE for uncanny image generation
│   └── anomaly_detector.py    # AI artifact detection system
├── data/
│   ├── raw/                  # Original CCTV footage
│   ├── processed/            # Preprocessed data
│   └── generated/            # AI-generated grotesque images
├── output/
│   ├── visualizations/       # Analysis visualizations
│   └── reports/              # JSON reports
├── requirements.txt          # Python dependencies
├── config.json              # Pipeline configuration
├── main_pipeline.py         # Main orchestration script
└── README.md               # This file
```

## Anomaly Patterns Detected

The system detects several types of AI artifacts:

1. **Glitch Lines**: Horizontal/vertical artifacts common in AI-generated images
2. **Color Aberrations**: Unnatural color shifts and channel misalignments
3. **Unnatural Edges**: Overly sharp or distorted edges
4. **Texture Artifacts**: Irregular patterns and textures
5. **Temporal Inconsistencies**: Frame-to-frame anomalies (for video analysis)

## Output

The system generates:
- **Grotesque Images**: Uncanny AI-generated surveillance imagery
- **Visualizations**: Multi-panel analysis showing detected anomalies
- **JSON Reports**: Detailed analysis results with statistics
- **Trained Models**: Saved neural network weights

## Ethical Considerations

This project is designed for research and artistic purposes. When using:
- Only access publicly available CCTV feeds
- Respect robots.txt and terms of service
- Consider privacy implications
- Use generated content responsibly

## Technical Details

### Grotesque Generation Process
- VAE architecture with custom distortion layers
- Artifact injection during decoding
- Style transfer loss for uncanny effects

### Anomaly Detection Pipeline
1. Object detection using YOLOv8
2. Pattern-based anomaly scoring
3. Neural network classification
4. Attention mechanism for artifact localization

## Future Enhancements

- Real-time video stream analysis
- More sophisticated temporal anomaly detection
- GAN-based generation for higher quality grotesque images
- Integration with more commercial security systems
- Web interface for visualization

## License

This project is for educational and research purposes. Please ensure compliance with all applicable laws and regulations when using this system.

## Acknowledgments

- YOLOv8 by Ultralytics
- PyTorch community
- OpenCV contributors