import os
import cv2
import numpy as np
from tqdm import tqdm

def load_images_from_folder(folder_path, img_size=(128, 128)):
    images = []
    labels = []

    for filename in tqdm(os.listdir(folder_path), desc="Loading images"):
        if not filename.endswith(('.jpg', '.jpeg', '.png')):
            continue

        label = 1 if 'dog' in filename.lower() else 0
        img_path = os.path.join(folder_path, filename)
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.resize(img, img_size)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            images.append(gray)
            labels.append(label)

    return np.array(images), np.array(labels)
