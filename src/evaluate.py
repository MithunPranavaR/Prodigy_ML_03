from sklearn.metrics import classification_report, accuracy_score

def evaluate_model(model, X_val, y_val):
    preds = model.predict(X_val)
    acc = accuracy_score(y_val, preds)
    report = classification_report(y_val, preds, target_names=['Cat', 'Dog'])
    
    print(f"\n✅ Accuracy: {acc * 100:.2f}%\n")
    print("📊 Classification Report:\n", report)
