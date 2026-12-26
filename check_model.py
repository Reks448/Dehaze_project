"""Quick health check:  python check_model.py [optional_image]
Confirms the DehazeNet weights really load and that the network reacts to the image."""
import sys
import cv2
import numpy as np
from ai_core import load_ai_model
from math_core import predict_transmission_ai

model = load_ai_model()                         # strict=True -> raises if anything is wrong
print("weights loaded OK")

path = sys.argv[1] if len(sys.argv) > 1 else "images/hazy_input.jpg"
img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
t = predict_transmission_ai(img, model)
print(f"transmission map {t.shape}: min {t.min():.3f}  max {t.max():.3f}  mean {t.mean():.3f}  std {t.std():.4f}")
assert t.shape == img.shape[:2], "output size should equal input size"
assert t.std() > 0.005, "map is flat - the network is not seeing the image"
print("OK - DehazeNet is working")
