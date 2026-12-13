
import os
import logging
import traceback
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


# =====================================================
# CONFIGURATION
# =====================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rice-api")

BASE_DIR = Path(__file__).resolve().parent

# Bisa diatur melalui environment variable MODEL_PATH
configured_model_path = os.getenv("MODEL_PATH")

if configured_model_path:
    MODEL_PATH = Path(configured_model_path)
    if not MODEL_PATH.is_absolute():
        MODEL_PATH = BASE_DIR / MODEL_PATH
else:
    # Prioritaskan nama file yang kamu upload sekarang
    candidates = [
        BASE_DIR / "padi_svm_bundle.pkl",
        BASE_DIR / "padi_svm_bundle2.pkl"
    ]

    MODEL_PATH = next(
        (p for p in candidates if p.is_file()),
        candidates[0]
    )

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

EXPECTED_FEATURES = 70


# =====================================================
# LOAD MODEL
# =====================================================

def load_model_bundle():

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    logger.info("Loading model: %s", MODEL_PATH)

    with open(MODEL_PATH, "rb") as f:
        loaded_bundle = pickle.load(f)

    required_keys = [
        "model",
        "scaler",
        "feature_names",
        "classes",
        "image_size",
        "C",
        "gamma",
        "model_type"
    ]

    for key in required_keys:
        if key not in loaded_bundle:
            raise ValueError(
                f"Missing bundle key: {key}"
            )

    model_data = loaded_bundle["model"]
    scaler_data = loaded_bundle["scaler"]

    if not isinstance(model_data, dict):
        raise TypeError(
            "Model must be a dictionary containing "
            "classes, gamma, C, and models."
        )

    for key in ["classes", "gamma", "C", "models"]:
        if key not in model_data:
            raise ValueError(
                f"Missing model key: {key}"
            )

    if scaler_data.n_features_in_ != EXPECTED_FEATURES:
        raise ValueError(
            f"Scaler expects {scaler_data.n_features_in_} "
            f"features, expected {EXPECTED_FEATURES}."
        )

    if len(loaded_bundle["classes"]) != len(model_data["classes"]):
        raise ValueError(
            "Number of class names does not match model classes."
        )

    if len(model_data["models"]) != 6:
        raise ValueError(
            f"Expected 6 OVO classifiers, "
            f"got {len(model_data['models'])}."
        )

    for i, clf in enumerate(model_data["models"]):

        sv = np.asarray(
            clf["support_vectors"]
        )

        dual = np.asarray(
            clf["dual_coef"]
        ).reshape(-1)

        if sv.ndim != 2 or sv.shape[1] != EXPECTED_FEATURES:
            raise ValueError(
                f"Invalid support vectors in classifier {i}: "
                f"{sv.shape}"
            )

        if sv.shape[0] != dual.size:
            raise ValueError(
                f"Support vector and dual coefficient mismatch "
                f"in classifier {i}."
            )

    logger.info("Model loaded successfully.")
    logger.info("Classes: %s", loaded_bundle["classes"])
    logger.info("Image size: %s", loaded_bundle["image_size"])
    logger.info("Feature count: %s", scaler_data.n_features_in_)

    return loaded_bundle


bundle = load_model_bundle()

model = bundle["model"]
scaler = bundle["scaler"]
class_names = bundle["classes"]
image_size = int(bundle["image_size"])


# =====================================================
# FASTAPI APPLICATION
# =====================================================

app = FastAPI(
    title="Rice Leaf Disease Classification API",
    description="Rice leaf disease classification using Manual RBF SVM OVO",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# =====================================================
# IMAGE PREPROCESSING
# =====================================================

def preprocess_image(contents):

    if not contents:
        raise ValueError("Uploaded file is empty.")

    image_array = np.frombuffer(
        contents,
        dtype=np.uint8
    )

    img = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if img is None:
        raise ValueError(
            "Invalid image. Please upload JPG, PNG, or WEBP."
        )

    # BGR -> RGB
    img = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2RGB
    )

    # Resize exactly as training preprocessing
    img = cv2.resize(
        img,
        (image_size, image_size),
        interpolation=cv2.INTER_LINEAR
    )

    return img


# =====================================================
# HSV FEATURE EXTRACTION
# =====================================================

def extract_hsv_features(img):

    hsv = cv2.cvtColor(
        img,
        cv2.COLOR_RGB2HSV
    )

    features = []

    # Mean and standard deviation
    for channel in range(3):

        channel_data = hsv[:, :, channel]

        features.append(
            np.mean(channel_data)
        )

        features.append(
            np.std(channel_data)
        )

    # Histogram
    for channel in range(3):

        hist_range = (
            [0, 180]
            if channel == 0
            else [0, 256]
        )

        hist = cv2.calcHist(
            [hsv],
            [channel],
            None,
            [8],
            hist_range
        )

        hist = hist.flatten()

        hist = hist / (
            hist.sum() + 1e-8
        )

        features.extend(hist)

    return np.asarray(
        features,
        dtype=np.float32
    )


# =====================================================
# GLCM FEATURE EXTRACTION
# =====================================================

def extract_glcm_features(img):

    gray = cv2.cvtColor(
        img,
        cv2.COLOR_RGB2GRAY
    )

    # Quantization: 256 -> 32 levels
    gray_quantized = (
        gray // 8
    ).astype(np.uint8)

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

    features = []

    for prop in properties:

        values = graycoprops(
            glcm,
            prop
        )

        for distance_index in range(
            len(distances)
        ):

            angle_values = values[
                distance_index, :
            ]

            features.append(
                np.mean(angle_values)
            )

            features.append(
                np.std(angle_values)
            )

    return np.asarray(
        features,
        dtype=np.float32
    )


# =====================================================
# LBP FEATURE EXTRACTION
# =====================================================

def extract_lbp_features(img):

    P = 8
    R = 1

    gray = cv2.cvtColor(
        img,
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
        bins=np.arange(
            0,
            n_bins + 1
        ),
        range=(0, n_bins)
    )

    hist = hist.astype(
        np.float32
    )

    hist = hist / (
        hist.sum() + 1e-8
    )

    return hist


# =====================================================
# COMBINE FEATURES
# =====================================================

def extract_combined_features(img):

    hsv_features = extract_hsv_features(img)

    glcm_features = extract_glcm_features(img)

    lbp_features = extract_lbp_features(img)

    combined = np.concatenate([
        hsv_features,
        glcm_features,
        lbp_features
    ])

    combined = combined.astype(
        np.float32
    )

    if combined.shape[0] != EXPECTED_FEATURES:
        raise ValueError(
            f"Feature extraction mismatch: "
            f"Expected {EXPECTED_FEATURES}, "
            f"got {combined.shape[0]}"
        )

    return combined.reshape(1, -1)


# =====================================================
# MANUAL RBF SVM OVO PREDICTION
# =====================================================

def predict_rbf_ovo_with_percentage(
    model_data,
    X
):

    X = np.asarray(
        X,
        dtype=np.float64
    )

    if X.ndim != 2 or X.shape[0] != 1:
        raise ValueError(
            f"Expected one sample, got {X.shape}"
        )

    classes = np.asarray(
        model_data["classes"]
    )

    gamma = float(
        model_data["gamma"]
    )

    votes = np.zeros(
        len(classes),
        dtype=np.int32
    )

    tie_scores = np.zeros(
        len(classes),
        dtype=np.float64
    )

    classifiers = model_data["models"]

    for clf in classifiers:

        sv = np.asarray(
            clf["support_vectors"],
            dtype=np.float64
        )

        dual_coef = np.asarray(
            clf["dual_coef"],
            dtype=np.float64
        ).reshape(-1)

        bias = float(
            clf["bias"]
        )

        # Squared Euclidean distance
        distances = (
            np.sum(X * X, axis=1).reshape(-1, 1)
            +
            np.sum(sv * sv, axis=1).reshape(1, -1)
            -
            2.0 * (X @ sv.T)
        )

        np.maximum(
            distances,
            0,
            out=distances
        )

        # RBF kernel
        kernel = np.exp(
            -gamma * distances
        )

        # Decision function
        decision = float(
            (kernel @ dual_coef).item()
            + bias
        )

        idx_i = np.where(
            classes == clf["class_i"]
        )[0]

        idx_j = np.where(
            classes == clf["class_j"]
        )[0]

        if len(idx_i) != 1 or len(idx_j) != 1:
            raise ValueError(
                "Classifier contains unknown class index."
            )

        idx_i = int(idx_i[0])
        idx_j = int(idx_j[0])

        # Preserve the exported OVO voting convention:
        # positive decision -> class_j
        # negative decision -> class_i

        if decision >= 0:
            votes[idx_j] += 1
        else:
            votes[idx_i] += 1

        tie_scores[idx_j] += decision
        tie_scores[idx_i] -= decision

    total_votes = len(classifiers)

    percentages = (
        votes.astype(np.float64)
        / total_votes
        * 100.0
    )

    # Tie-breaking
    scores = votes.astype(
        np.float64
    ) + (
        tie_scores /
        (
            np.max(np.abs(tie_scores))
            + 1e-12
        )
    ) * 1e-6

    winner_idx = int(
        np.argmax(scores)
    )

    return {
        "class_index": int(
            classes[winner_idx]
        ),

        "votes": int(
            votes[winner_idx]
        ),

        "total_votes": int(
            total_votes
        ),

        "voting_percentage": round(
            float(percentages[winner_idx]),
            2
        ),

        "class_percentages": {
            str(classes[i]): round(
                float(percentages[i]),
                2
            )
            for i in range(len(classes))
        }
    }


# =====================================================
# HOME ENDPOINT
# =====================================================

@app.get("/")
def home():

    return {
        "message": "Rice Leaf Disease API is running",
        "status": "success",
        "model": bundle["model_type"],
        "classes": class_names,
        "features": bundle["feature_names"],
        "total_features": scaler.n_features_in_,
        "image_size": image_size
    }


# =====================================================
# HEALTH ENDPOINT
# =====================================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": True,
        "model_type": bundle["model_type"]
    }


# =====================================================
# PREDICTION ENDPOINT
# =====================================================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    try:

        logger.info(
            "Prediction request: %s",
            file.filename
        )

        # Validate extension
        allowed_extensions = {
            ".jpg",
            ".jpeg",
            ".png",
            ".webp"
        }

        extension = Path(
            file.filename or ""
        ).suffix.lower()

        if extension not in allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail="Only JPG, JPEG, PNG, and WEBP are supported."
            )

        # Read file
        contents = await file.read(
            MAX_FILE_SIZE + 1
        )

        if len(contents) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Image size exceeds 10 MB."
            )

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty."
            )

        # Preprocessing
        img = preprocess_image(
            contents
        )

        logger.info(
            "Image preprocessed: %s",
            img.shape
        )

        # Feature extraction
        features = extract_combined_features(
            img
        )

        logger.info(
            "Extracted features: %s",
            features.shape
        )

        # Scaling
        scaled_features = scaler.transform(
            features
        ).astype(np.float64)

        if not np.isfinite(scaled_features).all():
            raise ValueError(
                "Scaled features contain NaN or infinity."
            )

        # Prediction
        result = predict_rbf_ovo_with_percentage(
            model,
            scaled_features
        )

        predicted_index = result["class_index"]

        if not 0 <= predicted_index < len(class_names):
            raise ValueError(
                f"Invalid predicted class index: {predicted_index}"
            )

        prediction = class_names[
            predicted_index
        ]

        logger.info(
            "Prediction successful: %s",
            prediction
        )

        return {
            "status": "success",
            "prediction": prediction,
            **result,
            "feature_names": bundle["feature_names"]
        }

    except HTTPException:
        raise

    except Exception as e:

        logger.error(
            "Prediction failed: %s",
            str(e)
        )

        logger.error(
            traceback.format_exc()
        )

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )

    finally:

        await file.close()
