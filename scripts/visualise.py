import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread("data/images/sample.jpg")
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
mask = cv2.imread("predicted_mask.png", cv2.IMREAD_GRAYSCALE)

# Overlay mask
overlay = image.copy()
overlay[mask>127] = [255,0,0]  # Red overlay for damage

alpha = 0.5
output = cv2.addWeighted(overlay, alpha, image, 1-alpha, 0)

plt.figure(figsize=(10,6))
plt.imshow(output)
plt.title("Damage Overlay")
plt.axis('off')
plt.show()
