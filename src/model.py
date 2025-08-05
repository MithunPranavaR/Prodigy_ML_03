from sklearn.svm import LinearSVC

def get_svm_model():
    return LinearSVC(random_state=42, max_iter=10000)
