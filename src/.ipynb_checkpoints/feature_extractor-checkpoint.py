from skimage.feature import hog

def extract_hog_features(images):
    hog_features = []

    for img in images:
        features = hog(img, 
                       orientations=9, 
                       pixels_per_cell=(8, 8),
                       cells_per_block=(2, 2), 
                       block_norm='L2-Hys')
        hog_features.append(features)

    return hog_features
