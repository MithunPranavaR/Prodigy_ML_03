import os
import joblib
from joblib import dump
from src.data_loader import load_images_from_folder
from src.feature_extractor import extract_hog_features
from src.model import get_svm_model
from src.train import train_model
from src.evaluate import evaluate_model
from src.utils import ensure_unzipped
from src.generate_submission import predict_and_save

def main():
    print("🚀 Starting Cat vs Dog Classification...")

    ensure_unzipped("data/train.zip", "data/train")
    ensure_unzipped("data/test1.zip", "data/test1")
    
    dataset_path = "data/train"  # Update this path to actual Kaggle dataset location
    images, labels = load_images_from_folder(dataset_path)

    print("🔍 Extracting HOG features...")
    features = extract_hog_features(images)
    
    MODEL_PATH = "models/svm_model.pkl"
    
    # Check if model already exists
    if os.path.exists(MODEL_PATH):
        print("✅ Model already trained. Loading from disk...")
        model = joblib.load(MODEL_PATH)
        predict_and_save(MODEL_PATH)
    else:
        print("🔁 Model not found.")
        #model = train_model()
        #joblib.dump(model, MODEL_PATH)
        print("📈 Training SVM model...")
        model = get_svm_model()
        model, X_val, y_val = train_model(model, features, labels)
    
        print("📊 Evaluating model...")
        evaluate_model(model, X_val, y_val)
    
        # Create models/ folder if it doesn't exist
        os.makedirs('models', exist_ok=True)
    
        # Save the trained model
        dump(model, 'models/svm_model.pkl')
        print("💾 Model saved to models/svm_model.pkl")
        print("✅ Done!")
        predict_and_save(MODEL_PATH)

if __name__ == "__main__":
    main()
