import os
import cv2
import numpy as np
import pandas as pd
from skimage.feature import hog
import joblib
from tqdm import tqdm

# Constants
TEST_DIR = "data/test1"
MODEL_PATH = "models/svm_model.pkl"
SUBMISSION_CSV = "submission.csv"
IMG_SIZE = 128

def extract_hog_features(img):
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return hog(img, orientations=9, pixels_per_cell=(8, 8),
               cells_per_block=(2, 2), block_norm='L2-Hys')

def load_test_images():
    features = []
    ids = []

    for file in tqdm(sorted(os.listdir(TEST_DIR), key=lambda x: int(x.split('.')[0]))):
        path = os.path.join(TEST_DIR, file)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        hog_feat = extract_hog_features(img)
        features.append(hog_feat)
        ids.append(int(file.split('.')[0]))  # Extract numeric ID for submission

    return np.array(features), ids

def predict_and_save(model_path):
    print("🔍 Loading model...")
    model = joblib.load(model_path)

    print("📸 Loading test images...")
    X_test, ids = load_test_images()

    print("🤖 Predicting...")
    preds = model.predict(X_test)

    print("📄 Saving to CSV...")
    df = pd.DataFrame({
        "id": ids,
        "label": preds
    })
    df.sort_values("id", inplace=True)
    df.to_csv(SUBMISSION_CSV, index=False)
    print(f"✅ Submission file saved as `{SUBMISSION_CSV}`")
    