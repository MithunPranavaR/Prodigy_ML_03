from sklearn.model_selection import train_test_split

def train_model(model, features, labels, test_size=0.2):
    X_train, X_val, y_train, y_val = train_test_split(
        features, labels, test_size=test_size, random_state=42, stratify=labels
    )

    model.fit(X_train, y_train)
    return model, X_val, y_val
