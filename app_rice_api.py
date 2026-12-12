from pathlib import Path
import pickle

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from skimage.feature import (
    graycomatrix,
    graycoprops,
    local_binary_pattern
)

# rice_svm_bundle.pkl harus berada satu folder dengan app.py
MODEL_PATH = Path(__file__).parent / "padi_svm_bundle.pkl"

with MODEL_PATH.open("rb") as f:
    bundle = pickle.load(f)

model = bundle["model"]          # hasil train_rbf_ovo()
scaler = bundle["scaler"]        # scaler_manual_final
feature_names = bundle["feature_names"]
class_names = bundle["classes"]  # nama kelas dari LabelEncoder
image_size = int(bundle["image_size"])

app = FastAPI(title="Rice Leaf Disease API")

# Untuk development. Saat deploy, ganti "*" dengan domain frontend.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def to_uint8_rgb(img):
    """Meniru fungsi to_uint8_rgb dari notebook."""
    if img.dtype != np.uint8:
        if img.max() <= 1.0:
            img = img * 255.0
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def extract_hsv_features(img):
    # Di notebook, HSV dipanggil dengan citra RGB uint8.
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    features = []

    for channel in range(3):
        channel_data = hsv[:, :, channel]
        features.append(np.mean(channel_data))
        features.append(np.std(channel_data))

    for channel in range(3):
        hist_range = [0, 180] if channel == 0 else [0, 256]
        hist = cv2.calcHist([hsv], [channel], None, [8], hist_range)
        hist = hist.flatten()
        hist = hist / (hist.sum() + 1e-8)
        features.extend(hist)

    return np.array(features, dtype=np.float32)


def extract_glcm_features(img):
    img_uint8 = to_uint8_rgb(img)
    gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
    gray_quantized = (gray // 8).astype(np.uint8)

    distances = [1, 2, 4]
    angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]

    glcm = graycomatrix(
        gray_quantized,
        distances=distances,
        angles=angles,
        levels=32,
        symmetric=True,
        normed=True
    )

    features = []
    properties = [
        "contrast", "homogeneity", "dissimilarity",
        "correlation", "ASM"
    ]

    for prop in properties:
        values = graycoprops(glcm, prop)
        for distance_index in range(len(distances)):
            angle_values = values[distance_index, :]
            features.append(np.mean(angle_values))
            features.append(np.std(angle_values))

    return np.array(features, dtype=np.float32)


# def extract_gabor_features(img):
#     img_uint8 = to_uint8_rgb(img)
#     gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
#     gray_float = gray.astype(np.float32) / 255.0

#     features = []
#     wavelengths = [4, 8, 16]
#     orientations = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]

#     for wavelength in wavelengths:
#         for theta in orientations:
#             kernel = cv2.getGaborKernel(
#                 (21, 21),
#                 sigma=4.0,
#                 theta=theta,
#                 lambd=wavelength,
#                 gamma=0.5,
#                 psi=0,
#                 ktype=cv2.CV_32F
#             )
#             response = cv2.filter2D(gray_float, cv2.CV_32F, kernel)
#             response = np.abs(response)
#             features.append(np.mean(response))
#             features.append(np.std(response))

#     return np.array(features, dtype=np.float32)


# def extract_hog_features(img):
#     img_uint8 = to_uint8_rgb(img)
#     gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)

#     features, _ = hog(
#         gray,
#         orientations=9,
#         pixels_per_cell=(8, 8),
#         cells_per_block=(2, 2),
#         block_norm="L2-Hys",
#         visualize=True,
#         feature_vector=True
#     )
#     return features


def extract_lbp_features(img):
    P = 8
    R = 1
    img_uint8 = to_uint8_rgb(img)
    gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)

    lbp_img = local_binary_pattern(gray, P, R, method="uniform")
    n_bins = P + 2

    hist, _ = np.histogram(
        lbp_img.ravel(),
        bins=np.arange(0, n_bins + 1),
        range=(0, n_bins)
    )
    hist = hist.astype(np.float32)
    hist = hist / (hist.sum() + 1e-8)
    return hist


def extract_combined_features(image_float):
    """
    Urutan dibuat sama dengan notebook:
    HSV, GLCM, HOG, Gabor, LBP.
    """
    image_uint8 = np.clip(
        image_float * 255.0, 0, 255
    ).astype(np.uint8)

    hsv_features = extract_hsv_features(image_uint8)
    glcm_features = extract_glcm_features(image_float)
    # hog_features = extract_hog_features(image_float)
    # gabor_features = extract_gabor_features(image_float)
    lbp_features = extract_lbp_features(image_float)

    return np.concatenate([
        hsv_features,
        glcm_features,
        # hog_features,
        # gabor_features,
        lbp_features
    ]).astype(np.float32).reshape(1, -1)


def predict_rbf_ovo(model_data, X):
    """
    Implementasi prediksi mengikuti fungsi predict_rbf_ovo
    pada notebook, untuk satu atau beberapa baris fitur.
    """
    X = np.asarray(X, dtype=np.float32)
    classes = model_data["classes"]
    gamma = model_data["gamma"]
    predictions = []

    for start in range(0, len(X), 64):
        X_batch = X[start:start + 64]

        votes = np.zeros(
            (len(X_batch), len(classes)), dtype=np.int32
        )
        confidence = np.zeros(
            (len(X_batch), len(classes)), dtype=np.float64
        )

        for clf in model_data["models"]:
            support_vectors = clf["support_vectors"]


            norm1 = np.sum(
                X_batch * X_batch, axis=1
            ).reshape(-1, 1)
            norm2 = np.sum(
                support_vectors * support_vectors, axis=1
            ).reshape(1, -1)

            distance = norm1 + norm2 - 2.0 * (
                X_batch @ support_vectors.T
            )
            np.maximum(distance, 0, out=distance)
            kernel = np.exp(-gamma * distance)

            decision = (
                kernel @ clf["dual_coef"] + clf["bias"]
            )

            idx_i = np.where(classes == clf["class_i"])[0][0]
            idx_j = np.where(classes == clf["class_j"])[0][0]

            positive = decision >= 0
            negative = ~positive

            votes[positive, idx_j] += 1
            votes[negative, idx_i] += 1

            confidence[:, idx_j] += decision
            confidence[:, idx_i] -= decision

        scores = votes.astype(np.float64) + (
            confidence / (
                np.max(np.abs(confidence), axis=1, keepdims=True)
                + 1e-12
            )
        ) * 1e-6

        predictions.extend(
            classes[np.argmax(scores, axis=1)].tolist()
        )

    return np.asarray(predictions)


@app.get("/")
def home():
    return {"message": "Rice Leaf Disease API is running"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "features": feature_names,
        "classes": class_names,
        "expected_feature_count": int(scaler.n_features_in_)
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    allowed_types = {
        "image/jpeg", "image/png", "image/webp"
    }
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Gunakan gambar JPG, PNG, atau WEBP."
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="File kosong.")

    image_array = np.frombuffer(content, dtype=np.uint8)
    bgr = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if bgr is None:
        raise HTTPException(
            status_code=400,
            detail="File tidak dapat dibaca sebagai gambar."
        )

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (image_size, image_size))
    rgb_float = rgb.astype(np.float32) / 255.0

    features = extract_combined_features(rgb_float)

    if features.shape[1] != scaler.n_features_in_:
        raise HTTPException(
            status_code=500,
            detail=(
                f"Jumlah fitur API ({features.shape[1]}) tidak cocok "
                f"dengan scaler ({scaler.n_features_in_})."
            )
        )

    scaled_features = scaler.transform(features).astype(np.float32)
    predicted_encoded = int(
        predict_rbf_ovo(model, scaled_features)[0]
    )
    predicted_label = class_names[predicted_encoded]

    return {
        "prediction": predicted_label,
        "class_index": predicted_encoded,
        "feature_names": feature_names
    }
