import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from model import WireUNet

# Training settings
IMG_SIZE = 256
BATCH_SIZE = 4
EPOCHS = 10
LEARNING_RATE = 0.001
MODEL_PATH = "wire_model.pth"

class WireDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.images = [f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png'))]
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        mask_name = img_name.replace('.jpg', '.png').replace('.jpeg', '.png')
        
        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, mask_name)
        
        # Read Image (Grayscale)
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        # Read Mask 
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        if image is None or mask is None:
            # Fallback for bad data
            image = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
            mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)

        # Resize
        image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
        mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE))
        
        # Normalize to [0, 1]
        image = image / 255.0
        mask = mask / 255.0
        
        # Add channel dim (1, H, W)
        image = np.expand_dims(image, axis=0).astype(np.float32)
        mask = np.expand_dims(mask, axis=0).astype(np.float32)
        
        return torch.from_numpy(image), torch.from_numpy(mask)

class Trainer:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = WireUNet().to(self.device)
        self.last_loss = 0.0
        self.is_ready = False
        self.load_model()
        
    def load_model(self):
        """Attempts to load the model from disk safely."""
        if os.path.exists(MODEL_PATH):
            try:
                state_dict = torch.load(MODEL_PATH, map_location=self.device)
                self.model.load_state_dict(state_dict)
                self.model.eval()
                self.is_ready = True
                print("Model loaded successfully.")
            except Exception as e:
                print(f"Warning: Failed to load model (might be corrupt or empty): {e}")
                self.is_ready = False
        else:
            self.is_ready = False

    def train(self, image_folder, mask_folder):
        print(f"Starting training on {self.device}...")
        
        dataset = WireDataset(image_folder, mask_folder)
        if len(dataset) == 0:
            return {"status": "error", "message": "No data found"}

        dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
        
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=LEARNING_RATE)
        
        self.model.train()
        
        for epoch in range(EPOCHS):
            epoch_loss = 0
            for images, masks in dataloader:
                images = images.to(self.device)
                masks = masks.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, masks)
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
            
            self.last_loss = epoch_loss / len(dataloader)
            print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {self.last_loss:.4f}")
            
        # Save Model
        try:
            torch.save(self.model.state_dict(), MODEL_PATH)
            self.is_ready = True
            self.model.eval()
        except Exception as e:
            print(f"Error saving model: {e}")
            
        return {"status": "success", "loss": self.last_loss, "epochs": EPOCHS}

    def predict(self, image):
        """ Runs inference on a single image """
        if not self.is_ready:
            # Last ditch effort if file exists but wasn't loaded (e.g. app restart)
            if not self.is_ready and os.path.exists(MODEL_PATH):
                self.load_model()
            
            if not self.is_ready:
                return None
            
        # Preprocess
        orig_h, orig_w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
        inp = resized / 255.0
        inp = np.expand_dims(inp, axis=0) # Channel
        inp = np.expand_dims(inp, axis=0) # Batch
        inp_tensor = torch.from_numpy(inp.astype(np.float32)).to(self.device)
        
        with torch.no_grad():
            output = self.model(inp_tensor)
            output = torch.sigmoid(output).cpu().numpy()[0][0]
            
        # Postprocess
        mask = (output > 0.5).astype(np.uint8) * 255
        mask = cv2.resize(mask, (orig_w, orig_h))
        return mask
