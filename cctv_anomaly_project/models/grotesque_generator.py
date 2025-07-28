import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.models import vgg19
import numpy as np
from PIL import Image
import os
from typing import List, Tuple, Optional
import random

class StyleTransferLoss(nn.Module):
    """Custom loss for creating grotesque/uncanny effects"""
    
    def __init__(self, device='cuda'):
        super().__init__()
        self.device = device
        
        # Load VGG19 for perceptual loss
        vgg = vgg19(pretrained=True).features.to(device).eval()
        self.vgg = vgg
        
        # Layers for style and content
        self.content_layers = ['conv_4']
        self.style_layers = ['conv_1', 'conv_2', 'conv_3', 'conv_4', 'conv_5']
        
        # Freeze VGG parameters
        for param in self.vgg.parameters():
            param.requires_grad = False
    
    def get_features(self, x):
        features = {}
        for name, layer in self.vgg._modules.items():
            x = layer(x)
            if name in ['4', '9', '18', '27', '36']:  # Key conv layers
                features[f'conv_{len(features)+1}'] = x
        return features
    
    def gram_matrix(self, x):
        b, c, h, w = x.size()
        features = x.view(b * c, h * w)
        gram = torch.mm(features, features.t())
        return gram.div(b * c * h * w)
    
    def grotesque_loss(self, generated, original):
        """Custom loss to create uncanny/grotesque effects"""
        # Distortion loss - encourage local distortions
        distortion = F.mse_loss(generated[:, :, 1:, :], generated[:, :, :-1, :]) * 0.5
        distortion += F.mse_loss(generated[:, :, :, 1:], generated[:, :, :, :-1]) * 0.5
        
        # Color aberration loss
        color_shift = torch.mean(torch.abs(generated - original.roll(shifts=3, dims=2)))
        
        # Noise injection loss
        noise = torch.randn_like(generated) * 0.1
        noise_loss = F.mse_loss(generated, original + noise)
        
        return distortion + color_shift * 0.3 + noise_loss * 0.2

class GrotesqueVAE(nn.Module):
    """Variational Autoencoder for generating grotesque imagery"""
    
    def __init__(self, latent_dim=512, image_size=256):
        super().__init__()
        self.latent_dim = latent_dim
        self.image_size = image_size
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
            
            nn.Conv2d(256, 512, 4, 2, 1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2),
            
            nn.Conv2d(512, 1024, 4, 2, 1),
            nn.BatchNorm2d(1024),
            nn.LeakyReLU(0.2),
        )
        
        # Calculate size after convolutions
        self.feature_size = image_size // 32
        self.flatten_size = 1024 * self.feature_size * self.feature_size
        
        # VAE layers
        self.fc_mu = nn.Linear(self.flatten_size, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_size, latent_dim)
        self.fc_decode = nn.Linear(latent_dim, self.flatten_size)
        
        # Decoder with distortion layers
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(1024, 512, 4, 2, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            
            # Distortion layer
            nn.Conv2d(512, 512, 3, 1, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            
            nn.ConvTranspose2d(512, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            
            # Another distortion layer
            nn.Conv2d(256, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            
            nn.ConvTranspose2d(64, 3, 4, 2, 1),
            nn.Tanh()
        )
        
        # Artifact generation layers
        self.artifact_generator = nn.Sequential(
            nn.Conv2d(3, 16, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(16, 3, 3, 1, 1),
            nn.Sigmoid()
        )
    
    def encode(self, x):
        h = self.encoder(x)
        h = h.view(h.size(0), -1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        h = self.fc_decode(z)
        h = h.view(h.size(0), 1024, self.feature_size, self.feature_size)
        return self.decoder(h)
    
    def add_artifacts(self, x):
        """Add AI artifacts and glitches"""
        # Random glitch patterns
        if random.random() > 0.5:
            # Horizontal glitch lines
            glitch_mask = torch.zeros_like(x)
            for _ in range(random.randint(1, 5)):
                y = random.randint(0, x.size(2) - 1)
                height = random.randint(1, 3)
                glitch_mask[:, :, y:y+height, :] = 1
            x = x * (1 - glitch_mask * 0.5) + torch.randn_like(x) * glitch_mask * 0.3
        
        # Apply artifact generator
        artifacts = self.artifact_generator(x)
        x = x * (1 - artifacts) + artifacts * torch.randn_like(x) * 0.5
        
        return x
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        
        # Add grotesque artifacts
        recon = self.add_artifacts(recon)
        
        return recon, mu, logvar

class CCTVDataset(Dataset):
    """Dataset for CCTV images"""
    
    def __init__(self, data_dir: str, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        
        # Get all image files
        self.images = []
        frames_dir = os.path.join(data_dir, "frames")
        if os.path.exists(frames_dir):
            self.images = [f for f in os.listdir(frames_dir) 
                          if f.endswith(('.jpg', '.png', '.jpeg'))]
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = os.path.join(self.data_dir, "frames", self.images[idx])
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image

class GrotesqueGenerator:
    """Main class for generating grotesque images"""
    
    def __init__(self, device='cuda', checkpoint_path: Optional[str] = None):
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.model = GrotesqueVAE().to(self.device)
        self.style_loss = StyleTransferLoss(self.device)
        
        if checkpoint_path and os.path.exists(checkpoint_path):
            self.model.load_state_dict(torch.load(checkpoint_path))
    
    def train(self, data_dir: str, epochs: int = 100, batch_size: int = 16):
        """Train the grotesque generator"""
        # Data transforms with augmentation for more variety
        transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        dataset = CCTVDataset(data_dir, transform=transform)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)
        
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-4)
        
        for epoch in range(epochs):
            for i, images in enumerate(dataloader):
                images = images.to(self.device)
                
                # Forward pass
                recon, mu, logvar = self.model(images)
                
                # Calculate losses
                recon_loss = F.mse_loss(recon, images)
                kld_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
                grotesque_loss = self.style_loss.grotesque_loss(recon, images)
                
                total_loss = recon_loss + kld_loss * 0.001 + grotesque_loss * 0.5
                
                # Backward pass
                optimizer.zero_grad()
                total_loss.backward()
                optimizer.step()
                
                if i % 10 == 0:
                    print(f"Epoch [{epoch}/{epochs}], Step [{i}/{len(dataloader)}], "
                          f"Loss: {total_loss.item():.4f}")
        
        # Save model
        torch.save(self.model.state_dict(), '../models/grotesque_vae.pth')
    
    def generate_grotesque_batch(self, num_images: int = 10) -> List[np.ndarray]:
        """Generate a batch of grotesque images"""
        self.model.eval()
        generated_images = []
        
        with torch.no_grad():
            # Generate from random latent vectors
            z = torch.randn(num_images, self.model.latent_dim).to(self.device)
            fake_images = self.model.decode(z)
            fake_images = self.model.add_artifacts(fake_images)
            
            # Convert to numpy arrays
            for img in fake_images:
                img = img.cpu().numpy().transpose(1, 2, 0)
                img = (img * 0.5 + 0.5) * 255  # Denormalize
                img = np.clip(img, 0, 255).astype(np.uint8)
                generated_images.append(img)
        
        return generated_images

if __name__ == "__main__":
    generator = GrotesqueGenerator()
    # Train on collected CCTV data
    generator.train("../data/raw", epochs=50)
    
    # Generate some grotesque images
    grotesque_images = generator.generate_grotesque_batch(20)
    
    # Save generated images
    os.makedirs("../data/generated", exist_ok=True)
    for i, img in enumerate(grotesque_images):
        Image.fromarray(img).save(f"../data/generated/grotesque_{i:04d}.png")