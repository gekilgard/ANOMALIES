import requests
import os
import time
import cv2
import numpy as np
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import logging
from datetime import datetime
import json
from typing import List, Dict, Optional
import hashlib

class CCTVScraper:
    """
    Scraper for public CCTV footage from various sources.
    Only scrapes publicly available feeds with proper attribution.
    """
    
    def __init__(self, output_dir: str = "../data/raw"):
        self.output_dir = output_dir
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Research Bot) - Academic Research Project'
        })
        
        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        
        # Create output directories
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, "frames"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "metadata"), exist_ok=True)
        
        # Public CCTV sources (these are examples - you'll need to find actual public feeds)
        self.public_sources = [
            {
                "name": "earthcam",
                "base_url": "https://www.earthcam.com",
                "type": "stream",
                "description": "Public webcams from around the world"
            },
            {
                "name": "insecam",
                "base_url": "http://www.insecam.org",
                "type": "snapshot",
                "description": "Public IP cameras"
            },
            {
                "name": "opentopia",
                "base_url": "http://www.opentopia.com",
                "type": "mixed",
                "description": "Open access cameras"
            }
        ]
        
    def check_robots_txt(self, url: str) -> bool:
        """Check if scraping is allowed according to robots.txt"""
        try:
            parsed = urlparse(url)
            robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
            response = self.session.get(robots_url, timeout=10)
            
            if response.status_code == 200:
                # Simple check - in production use robotparser
                content = response.text.lower()
                if "disallow: /" in content:
                    self.logger.warning(f"Scraping disallowed for {url}")
                    return False
            return True
        except:
            return True  # Assume allowed if can't check
    
    def extract_frames_from_stream(self, stream_url: str, duration: int = 60, fps: int = 1) -> List[np.ndarray]:
        """Extract frames from a video stream"""
        frames = []
        cap = cv2.VideoCapture(stream_url)
        
        if not cap.isOpened():
            self.logger.error(f"Failed to open stream: {stream_url}")
            return frames
        
        frame_interval = int(cap.get(cv2.CAP_PROP_FPS) / fps)
        frame_count = 0
        
        start_time = time.time()
        while time.time() - start_time < duration:
            ret, frame = cap.read()
            if not ret:
                break
                
            if frame_count % frame_interval == 0:
                frames.append(frame)
                
            frame_count += 1
        
        cap.release()
        return frames
    
    def detect_people_in_frame(self, frame: np.ndarray) -> bool:
        """Use basic person detection to filter frames with people"""
        # Using OpenCV's HOG person detector
        hog = cv2.HOGDescriptor()
        hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        
        # Detect people
        (rects, weights) = hog.detectMultiScale(
            frame,
            winStride=(4, 4),
            padding=(8, 8),
            scale=1.05
        )
        
        return len(rects) > 0
    
    def save_frame(self, frame: np.ndarray, source: str, timestamp: str) -> str:
        """Save frame with metadata"""
        # Generate unique filename
        frame_hash = hashlib.md5(frame.tobytes()).hexdigest()[:8]
        filename = f"{source}_{timestamp}_{frame_hash}.jpg"
        filepath = os.path.join(self.output_dir, "frames", filename)
        
        # Save frame
        cv2.imwrite(filepath, frame)
        
        # Save metadata
        metadata = {
            "filename": filename,
            "source": source,
            "timestamp": timestamp,
            "has_people": self.detect_people_in_frame(frame),
            "resolution": f"{frame.shape[1]}x{frame.shape[0]}",
            "hash": frame_hash
        }
        
        metadata_file = os.path.join(self.output_dir, "metadata", f"{filename}.json")
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        return filepath
    
    def scrape_public_feeds(self, max_frames: int = 1000):
        """Main scraping function"""
        self.logger.info(f"Starting scraping process. Target: {max_frames} frames")
        
        frames_collected = 0
        
        # Example: Scraping from public webcam APIs
        # You'll need to implement specific scrapers for each source
        
        # Example public webcam feed URLs (these are placeholders)
        public_feeds = [
            # Add actual public feed URLs here
            # These should be legally accessible public cameras
        ]
        
        for feed_url in public_feeds:
            if frames_collected >= max_frames:
                break
                
            if not self.check_robots_txt(feed_url):
                continue
                
            try:
                self.logger.info(f"Processing feed: {feed_url}")
                frames = self.extract_frames_from_stream(feed_url, duration=30, fps=0.5)
                
                for frame in frames:
                    if self.detect_people_in_frame(frame):
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        self.save_frame(frame, "public_feed", timestamp)
                        frames_collected += 1
                        
                        if frames_collected >= max_frames:
                            break
                
                # Be respectful - add delay between requests
                time.sleep(5)
                
            except Exception as e:
                self.logger.error(f"Error processing feed {feed_url}: {e}")
                continue
        
        self.logger.info(f"Scraping complete. Collected {frames_collected} frames")
        
    def scrape_static_images(self, search_terms: List[str] = ["campus security camera", "university cctv"]):
        """Scrape static CCTV images from web searches"""
        # This is a placeholder - implement actual image search scraping
        # Consider using APIs like Bing Image Search API or Google Custom Search API
        pass

if __name__ == "__main__":
    scraper = CCTVScraper()
    # Note: You'll need to add actual public feed URLs
    scraper.scrape_public_feeds(max_frames=100)