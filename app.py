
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


# =====================================
# LOAD MODEL DARI KAGGLE
# =====================================

MODEL_PATH = Path(__file__).parent / "padi_svm_bundle2.pkl"

with open(MODEL_PATH, "rb") as f:
    bundle = pickle.load(f)

model = bundle["model"]
scaler = bundle["scaler"]
class_names = bundle["classes"]
image_size = bundle["image_size"]

app = FastAPI(title="Rice Leaf Disease Classification API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# =====================================
# PREPROCESSING
# =====================================

def to_uint8_rgb(img):
    if img.dtype != np.uint8:
        if img.max() <= 1.0:
            img = img * 255.0

        img = np.clip(img, 0, 255).astype(np.uint8)

    return img


# =====================================
# HSV
# =====================================

def extract_hsv_features(img):

    hsv = cv2.cvtColor(
        img,
        cv2.COLOR_RGB2HSV
    )

    features = []

    for channel in range(3):
        channel_data = hsv[:, :, channel]

        features.append(np.mean(channel_data))
        features.append(np.std(channel_data))

    for channel in range(3):

        if channel == 0:
            hist_range = [0, 180]
        else:
            hist_range = [0, 256]

        hist = cv2.calcHist(
            [hsv],
            [channel],
            None,
            [8],
            hist_range
        )

        hist = hist.flatten()
        hist = hist / (hist.sum() + 1e-8)

        features.extend(hist)

    return np.array(features, dtype=np.float32)


# =====================================
# GLCM
# =====================================

def extract_glcm_features(img):

    features = []

    img_uint8 = to_uint8_rgb(img)

    gray = cv2.cvtColor(
        img_uint8,
        cv2.COLOR_RGB2GRAY
    )

    gray_quantized = (gray // 8).astype(np.uint8)

    distances = [1, 2, 4]

    angles = [
        0,
        np.pi / 4,
        np.pi / 2,
        3 * np.pi / 4
    ]

    glcm = graycomatrix(
        gray_quantized,
        distances=distances,
        angles=angles,
        levels=32,
        symmetric=True,
        normed=True
    )

    properties = [
        "contrast",
        "homogeneity",
        "dissimilarity",
        "correlation",
        "ASM"
    ]

    for prop in properties:

        values = graycoprops(glcm, prop)

        for distance_index in range(len(distances)):

            angle_values = values[distance_index, :]

            features.append(np.mean(angle_values))
            features.append(np.std(angle_values))

    return np.array(features, dtype=np.float32)


# =====================================
# LBP
# =====================================

def extract_lbp_features(img):

    P = 8
    R = 1

    img_uint8 = to_uint8_rgb(img)

    gray = cv2.cvtColor(
        img_uint8,
        cv2.COLOR_RGB2GRAY
    )

    lbp_img = local_binary_pattern(
        gray,
        P,
        R,
        method="uniform"
    )

    n_bins = P + 2

    hist, _ = np.histogram(
        lbp_img.ravel(),
        bins=np.arange(0, n_bins + 1),
        range=(0, n_bins)
    )

    hist = hist.astype(np.float32)

    hist = hist / (hist.sum() + 1e-8)

    return hist


# =====================================
# COMBINE FEATURES
# =====================================

def extract_combined_features(image):

    image_uint8 = np.clip(
        image * 255.0,
        0,
        255
    ).astype(np.uint8)

    hsv_features = extract_hsv_features(image_uint8)
    glcm_features = extract_glcm_features(image)
    lbp_features = extract_lbp_features(image)

    combined = np.concatenate([
        hsv_features,
        glcm_features,
        lbp_features
    ])

    return combined.astype(np.float32).reshape(1, -1)


# =====================================
# MANUAL RBF SVM OVO PREDICTION
# =====================================

def predict_rbf_ovo_with_percentage(model_data, X):

    X = np.asarray(X, dtype=np.float32)

    classes = model_data["classes"]
    gamma = model_data["gamma"]

    votes = np.zeros(len(classes), dtype=np.int32)
    tie_scores = np.zeros(len(classes), dtype=np.float64)

    for clf in model_data["models"]:

        sv = clf["support_vectors"]

        K = (
            np.sum(X * X, axis=1).reshape(-1, 1)
            + np.sum(sv * sv, axis=1).reshape(1, -1)
            - 2.0 * (X @ sv.T)
        )

        np.maximum(K, 0, out=K)

        K = np.exp(-gamma * K)

        decision = float(
            K @ clf["dual_coef"] + clf["bias"]
        )

        idx_i = np.where(classes == clf["class_i"])[0][0]
        idx_j = np.where(classes == clf["class_j"])[0][0]

        if decision >= 0:
            votes[idx_j] += 1
        else:
            votes[idx_i] += 1

        tie_scores[idx_j] += decision
        tie_scores[idx_i] -= decision

    total = len(model_data["models"])

    percentages = votes / total * 100

    scores = votes.astype(np.float64) + (
        tie_scores /
        (np.max(np.abs(tie_scores)) + 1e-12)
    ) * 1e-6

    winner_idx = int(np.argmax(scores))

    return {
        "class_index": int(classes[winner_idx]),
        "votes": int(votes[winner_idx]),
        "total_votes": int(total),
        "voting_percentage": round(
            float(percentages[winner_idx]), 2
        ),
        "class_percentages": {
            str(classes[i]): round(
                float(percentages[i]), 2
            )
            for i in range(len(classes))
        }
    }


# =====================================
# API ROUTES
# =====================================

@app.get("/")
def home():
    return {
        "message": "Rice Leaf Disease API is running",
        "model": bundle["model_type"],
        "features": bundle["feature_names"],
        "image_size": image_size
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if file.content_type not in [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]:
        raise HTTPException(
            status_code=400,
            detail="File must be JPG, PNG, or WEBP"
        )

    contents = await file.read()

    image_array = np.frombuffer(
        contents,
        dtype=np.uint8
    )

    img = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if img is None:
        raise HTTPException(
            status_code=400,
            detail="Invalid image"
        )

    # BGR -> RGB
    img = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2RGB
    )

    # Resize sesuai notebook
    img = cv2.resize(
        img,
        (image_size, image_size)
    )

    # Normalisasi 0-1
    img = img.astype(np.float32) / 255.0

    # Ekstraksi fitur
    features = extract_combined_features(img)

    # Validasi jumlah fitur
    if features.shape[1] != scaler.n_features_in_:
        raise HTTPException(
            status_code=500,
            detail=(
                f"Feature mismatch: API={features.shape[1]}, "
                f"Model={scaler.n_features_in_}"
            )
        )

    # Scaling menggunakan scaler Kaggle
    scaled_features = scaler.transform(
        features
    ).astype(np.float32)

    # Prediksi menggunakan model Kaggle
    result = predict_rbf_ovo_with_percentage(
        model,
        scaled_features
    )

    predicted_index = result["class_index"]

    return {
        "prediction": class_names[predicted_index],
        **result,
        "feature_names": bundle["feature_names"]
    }
