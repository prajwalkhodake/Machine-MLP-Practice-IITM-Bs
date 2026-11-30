import os
import zipfile
import warnings
import numpy as np
from PIL import Image
from scipy.ndimage import rotate
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, accuracy_score

warnings.filterwarnings("ignore")

ZIP_PATH = "/Users/prajwalkhodake/IITM BS/MLP/archive.zip"
EXTRACT_DIR = "mask_dataset"
RUN_Q2 = True

if not os.path.exists(EXTRACT_DIR):
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        z.extractall(EXTRACT_DIR)

images = []
labels = []

for root, dirs, files in os.walk(EXTRACT_DIR):
    folder_name = os.path.basename(root)
    if folder_name in ["with_mask", "without_mask"]:
        for fname in sorted(files):
            if fname.startswith(".") or not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            fpath = os.path.join(root, fname)
            img = Image.open(fpath).convert("L").resize((100, 100))
            images.append(np.array(img, dtype=np.float32).flatten() / 255.0)
            labels.append(folder_name)

images = np.array(images, dtype=np.float32)
labels = np.array(labels)

print("Q1 - without_mask count:", np.sum(labels == "without_mask"))

le = LabelEncoder()
y = le.fit_transform(labels)

X_train, X_test, y_train, y_test = train_test_split(
    images, y, test_size=0.2, random_state=0
)

def augment_image(images, labels, angles, augmentation_factor):
    n = len(images)
    augmented_images = np.empty((n * (1 + augmentation_factor), images.shape[1]), dtype=np.float32)
    augmented_labels = np.empty(n * (1 + augmentation_factor), dtype=labels.dtype)

    augmented_images[:n] = images
    augmented_labels[:n] = labels

    pos = n
    angle_idx = 0
    for i in range(n):
        img_2d = images[i].reshape(100, 100)
        lbl = labels[i]
        for _ in range(augmentation_factor):
            rot = rotate(img_2d, angles[angle_idx], reshape=False).flatten()
            augmented_images[pos] = rot
            augmented_labels[pos] = lbl
            pos += 1
            angle_idx += 1

    return augmented_images, augmented_labels

np.random.seed(0)
augmentation_factor = 2
angle_of_rotation = np.random.uniform(-180, 180, size=augmentation_factor * len(X_train))

X_train_aug, y_train_aug = augment_image(X_train, y_train, angle_of_rotation, augmentation_factor)

interleaved_labels = np.repeat(y_train, 1 + augmentation_factor)

print("Q3 - sum(augmented_labels[7000:8000]) [orig + aug]:", int(np.sum(y_train_aug[7000:8000])))
print("Q3 - sum(augmented_labels[7000:8000]) [interleaved]:", int(np.sum(interleaved_labels[7000:8000])))

rf_full = RandomForestClassifier(random_state=0, n_jobs=-1)
rf_full.fit(X_train_aug, y_train_aug)

top_100 = np.argsort(rf_full.feature_importances_)[::-1][:100]

rf_top100 = RandomForestClassifier(random_state=0, n_jobs=-1)
rf_top100.fit(X_train_aug[:, top_100], y_train_aug)
y_pred_rf = rf_top100.predict(X_test[:, top_100])
misclassified = int(np.sum(y_pred_rf != y_test))
print("Q4 - Misclassified test images (top 100 RF features):", misclassified)

pca = PCA(n_components=100, random_state=0)
X_train_pca = pca.fit_transform(X_train_aug)
X_test_pca = pca.transform(X_test)

rf_pca = RandomForestClassifier(random_state=0, n_jobs=-1)
rf_pca.fit(X_train_pca, y_train_aug)
y_pred_pca = rf_pca.predict(X_test_pca)
acc_pca = accuracy_score(y_test, y_pred_pca)
print(f"Q5 - PCA + RF Test Accuracy: {acc_pca:.4f} (2 dec: {acc_pca:.2f})")

if RUN_Q2:
    clf = LogisticRegression(random_state=0, max_iter=500, tol=0.001, C=10)
    clf.fit(X_train, y_train)
    y_pred_lr = clf.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred_lr).ravel()
    print("Q2 - False Positives (without_mask as positive):", int(fp))