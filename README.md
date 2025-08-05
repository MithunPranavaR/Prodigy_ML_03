# 🐶🐱 Cat vs Dog Classifier (HOG + SVM)

A classical ML approach using Histogram of Oriented Gradients (HOG) and Support Vector Machine (SVM) to classify cats and dogs from the Kaggle dataset.

## 🧠 Tech Stack
- Python
- OpenCV
- scikit-learn
- scikit-image
- HOG Feature Engineering
- Linear SVM

## 📁 Structure

- `src/` → Core logic (data loading, HOG, SVM, train, eval)
- `main.py` → Entry point to run full training pipeline
- `notebooks/` → EDA or experiments
- `requirements.txt` → Install dependencies

## 💾 Dataset
[Kaggle Food-101](https://www.kaggle.com/c/dogs-vs-cats/data)
download the train and test zip files from above given kaggle link and place that in data folder data after creating it if not available 

## ✅ Run

```bash
pip install -r requirements.txt
python main.py
