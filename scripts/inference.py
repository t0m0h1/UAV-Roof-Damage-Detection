import torch
import cv2
import numpy as np
from utils.dataset import UAVDamageDataset
from scripts.train import UNet

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load model
model = UNet().to(device)
model.load_state_dict(torch.load("models/unet_model.pth", map_location=device))
model.eval()

# Load dataset (or a single image)
dataset = UAVDamageDataset("data/images", "data/masks")
sample = dataset[0]
image_tensor = torch.tensor(sample['image']).unsqueeze(0).to(device)

with torch.no_grad():
    pred_mask = model(image_tensor).cpu().squeeze().numpy()

# Save mask
pred_mask_uint8 = (pred_mask*255).astype(np.uint8)
cv2.imwrite("predicted_mask.png", pred_mask_uint8)
print("Prediction saved as predicted_mask.png")
