
import logging
import os
import pickle
import traceback
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from skimage.feature import (
    graycomatrix,
    graycoprops,
    hog,
    local_binary_pattern
)


# =========================================================
# 1. CONFIGURATION
# =========================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("padi-api")

BASE_DIR = Path(__file__).resolve().parent
MAX_FILE_SIZE = 10 * 1024 * 1024

MODEL_PATH_ENV = os.getenv("MODEL_PATH")

if MODEL_PATH_ENV:
    candidate = Path(MODEL_PATH_ENV)
    MODEL_PATH = (
        candidate
        if candidate.is_absolute()
        else BASE_DIR / candidate
    )
else:
    MODEL_PATH = BASE_DIR / "padi_svm_bundle.pkl"

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp"
}

SUPPORTED_FEATURES = {
    "HSV",
    "GLCM",
    "Gabor",
    "HOG",
    "LBP"
}

GLCM_DISTANCES = [1, 2, 4]

GLCM_ANGLES = [
    0,
    np.pi / 4,
    np.pi / 2,
    3 * np.pi / 4
]

LBP_P = 8
LBP_R = 1


# =========================================================
# 2. MODEL LOADER
# =========================================================

def load_model_bundle(model_path: Path) -> dict[str, Any]:

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {model_path}. "
            "Pastikan padi_svm_bundle.pkl berada satu folder "
            "dengan app.py."
        )

    logger.info("Loading model: %s", model_path)

    # Hanya load pickle dari sumber yang dipercaya.
    with model_path.open("rb") as file:
        bundle = pickle.load(file)

    required_keys = {
        "model",
        "scaler",
        "feature_names",
        "classes",
        "image_size",
        "C",
        "gamma",
        "model_type"
    }

    missing_keys = required_keys.difference(bundle.keys())

    if missing_keys:
        raise ValueError(
            f"Key bundle tidak lengkap: {sorted(missing_keys)}"
        )

    feature_names = list(bundle["feature_names"])

    if not feature_names:
        raise ValueError("Feature names kosong.")

    invalid_features = (
        set(feature_names) - SUPPORTED_FEATURES
    )

    if invalid_features:
        raise ValueError(
            f"Fitur tidak dikenal: {sorted(invalid_features)}"
        )

    if len(feature_names) != len(set(feature_names)):
        raise ValueError("Terdapat nama fitur duplikat.")

    model_data = bundle["model"]
    scaler = bundle["scaler"]
    class_names = list(bundle["classes"])

    if not isinstance(model_data, dict):
        raise TypeError(
            "Struktur model harus berupa dictionary."
        )

    required_model_keys = {
        "classes",
        "gamma",
        "C",
        "models"
    }

    missing_model_keys = (
        required_model_keys - set(model_data.keys())
    )

    if missing_model_keys:
        raise ValueError(
            f"Struktur model tidak lengkap: "
            f"{sorted(missing_model_keys)}"
        )

    model_classes = np.asarray(model_data["classes"])

    if len(class_names) != len(model_classes):
        raise ValueError(
            "Jumlah nama kelas tidak sesuai dengan model."
        )

    expected_classifiers = (
        len(model_classes) * (len(model_classes) - 1) // 2
    )

    if len(model_data["models"]) != expected_classifiers:
        raise ValueError(
            "Jumlah classifier OVO tidak sesuai."
        )

    if not hasattr(scaler, "n_features_in_"):
        raise ValueError(
            "Scaler tidak memiliki n_features_in_."
        )

    if int(bundle["image_size"]) <= 0:
        raise ValueError("Image size tidak valid.")

    if int(scaler.n_features_in_) <= 0:
        raise ValueError("Jumlah fitur scaler tidak valid.")

    for index, classifier in enumerate(model_data["models"]):

        required_classifier_keys = {
            "class_i",
            "class_j",
            "support_vectors",
            "dual_coef",
            "bias"
        }

        missing = (
            required_classifier_keys - set(classifier.keys())
        )

        if missing:
            raise ValueError(
                f"Classifier {index} tidak lengkap: {missing}"
            )

        support_vectors = np.asarray(
            classifier["support_vectors"]
        )

        dual_coef = np.asarray(
            classifier["dual_coef"]
        ).reshape(-1)

        if support_vectors.ndim != 2:
            raise ValueError(
                f"Support vector classifier {index} tidak valid."
            )

        if (
            support_vectors.shape[1]
            != scaler.n_features_in_
        ):
            raise ValueError(
                f"Dimensi fitur classifier {index} "
                "tidak cocok dengan scaler."
            )

        if support_vectors.shape[0] != len(dual_coef):
            raise ValueError(
                f"Support vector dan dual coefficient "
                f"tidak cocok pada classifier {index}."
            )

    logger.info("Model berhasil dimuat.")
    logger.info("Model type: %s", bundle["model_type"])
    logger.info("Feature names: %s", feature_names)
    logger.info("Classes: %s", class_names)
    logger.info("Total features: %s", scaler.n_features_in_)

    return bundle


# Load model saat aplikasi dimulai.
bundle = load_model_bundle(MODEL_PATH)

model = bundle["model"]
scaler = bundle["scaler"]

feature_names = list(bundle["feature_names"])
class_names = list(bundle["classes"])

IMAGE_SIZE = int(bundle["image_size"])
EXPECTED_FEATURES = int(scaler.n_features_in_)


# =========================================================
# 3. FASTAPI APPLICATION
# =========================================================

app = FastAPI(
    title="Rice Leaf Disease Classification API",
    description=(
        "Klasifikasi penyakit daun padi menggunakan "
        "kombinasi fitur HSV, GLCM, Gabor, HOG, LBP "
        "dan Manual RBF SVM One-vs-One."
    ),
    version="3.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# =========================================================
# 4. IMAGE PREPROCESSING
# =========================================================

def to_uint8_rgb(image: np.ndarray) -> np.ndarray:

    if image.dtype != np.uint8:

        image = np.asarray(image)

        if image.size and float(np.max(image)) <= 1.0:
            image = image * 255.0

        image = np.clip(
            image,
            0,
            255
        ).astype(np.uint8)

    return image


def preprocess_image(contents: bytes) -> np.ndarray:

    if not contents:
        raise ValueError("Gambar kosong.")

    image_array = np.frombuffer(
        contents,
        dtype=np.uint8
    )

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError(
            "Gambar tidak dapat dibaca."
        )

    # BGR -> RGB
    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    # Resize sesuai notebook.
    image = cv2.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    # Normalisasi pixel 0-1.
    image = image.astype(
        np.float32
    ) / 255.0

    return image


# =========================================================
# 5. HSV FEATURE EXTRACTION
# =========================================================

def extract_hsv_features(image: np.ndarray) -> np.ndarray:

    image_uint8 = to_uint8_rgb(image)

    hsv = cv2.cvtColor(
        image_uint8,
        cv2.COLOR_RGB2HSV
    )

    features = []

    # Mean dan standard deviation.
    for channel in range(3):

        channel_data = hsv[:, :, channel]

        features.append(np.mean(channel_data))
        features.append(np.std(channel_data))

    # Histogram 8 bin setiap channel.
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
        hist = hist / (hist.sum() + 1e-8)

        features.extend(hist)

    return np.asarray(
        features,
        dtype=np.float32
    )


# =========================================================
# 6. GLCM FEATURE EXTRACTION
# =========================================================

def extract_glcm_features(image: np.ndarray) -> np.ndarray:

    image_uint8 = to_uint8_rgb(image)

    gray = cv2.cvtColor(
        image_uint8,
        cv2.COLOR_RGB2GRAY
    )

    gray_quantized = (
        gray // 8
    ).astype(np.uint8)

    glcm = graycomatrix(
        gray_quantized,
        distances=GLCM_DISTANCES,
        angles=GLCM_ANGLES,
        levels=32,
        symmetric=True,
        normed=True
    )

    properties = [
        "contrast",
        "homogeneity",
        "energy",
        "dissimilarity",
        "correlation"
    ]

    features = []

    for prop in properties:

        values = graycoprops(
            glcm,
            prop
        )

        for distance_index in range(
            len(GLCM_DISTANCES)
        ):

            angle_values = values[
                distance_index,
                :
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


# =========================================================
# 7. GABOR FEATURE EXTRACTION
# =========================================================

def extract_gabor_features(image: np.ndarray) -> np.ndarray:

    image_uint8 = to_uint8_rgb(image)

    gray = cv2.cvtColor(
        image_uint8,
        cv2.COLOR_RGB2GRAY
    )

    gray_float = (
        gray.astype(np.float32) / 255.0
    )

    wavelengths = [4, 8, 16]

    orientations = [
        0,
        np.pi / 4,
        np.pi / 2,
        3 * np.pi / 4
    ]

    features = []

    for wavelength in wavelengths:

        for theta in orientations:

            kernel = cv2.getGaborKernel(
                (21, 21),
                sigma=4.0,
                theta=theta,
                lambd=wavelength,
                gamma=0.5,
                psi=0,
                ktype=cv2.CV_32F
            )

            response = cv2.filter2D(
                gray_float,
                cv2.CV_32F,
                kernel
            )

            response = np.abs(response)

            features.append(np.mean(response))
            features.append(np.std(response))

    return np.asarray(
        features,
        dtype=np.float32
    )


# =========================================================
# 8. HOG FEATURE EXTRACTION
# =========================================================

def extract_hog_features(image: np.ndarray) -> np.ndarray:

    image_uint8 = to_uint8_rgb(image)

    gray = cv2.cvtColor(
        image_uint8,
        cv2.COLOR_RGB2GRAY
    )

    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=False,
        feature_vector=True
    )

    return np.asarray(
        features,
        dtype=np.float32
    )


# =========================================================
# 9. LBP FEATURE EXTRACTION
# =========================================================

def extract_lbp_features(image: np.ndarray) -> np.ndarray:

    image_uint8 = to_uint8_rgb(image)

    gray = cv2.cvtColor(
        image_uint8,
        cv2.COLOR_RGB2GRAY
    )

    lbp_image = local_binary_pattern(
        gray,
        LBP_P,
        LBP_R,
        method="uniform"
    )

    n_bins = LBP_P + 2

    histogram, _ = np.histogram(
        lbp_image.ravel(),
        bins=np.arange(0, n_bins + 1),
        range=(0, n_bins)
    )

    histogram = histogram.astype(
        np.float32
    )

    histogram = histogram / (
        histogram.sum() + 1e-8
    )

    return histogram


# =========================================================
# 10. COMBINED FEATURE EXTRACTION
# =========================================================

FEATURE_EXTRACTORS = {
    "HSV": extract_hsv_features,
    "GLCM": extract_glcm_features,
    "Gabor": extract_gabor_features,
    "HOG": extract_hog_features,
    "LBP": extract_lbp_features
}


def extract_combined_features(
    image: np.ndarray
) -> np.ndarray:

    extracted_features = []

    # Urutan mengikuti BEST_COMBINATION di notebook.
    for feature_name in feature_names:

        extractor = FEATURE_EXTRACTORS.get(
            feature_name
        )

        if extractor is None:
            raise ValueError(
                f"Extractor tidak tersedia: {feature_name}"
            )

        feature_vector = extractor(image)

        extracted_features.append(
            feature_vector
        )

    combined = np.concatenate(
        extracted_features
    ).astype(np.float32)

    if len(combined) != EXPECTED_FEATURES:

        raise ValueError(
            f"Jumlah fitur tidak cocok. "
            f"Model membutuhkan {EXPECTED_FEATURES}, "
            f"API menghasilkan {len(combined)}."
        )

    return combined.reshape(1, -1)


# =========================================================
# 11. RBF KERNEL
# =========================================================

def rbf_kernel(
    X1: np.ndarray,
    X2: np.ndarray,
    gamma: float
) -> np.ndarray:

    X1 = np.asarray(
        X1,
        dtype=np.float32
    )

    X2 = np.asarray(
        X2,
        dtype=np.float32
    )

    norm1 = np.sum(
        X1 * X1,
        axis=1
    ).reshape(-1, 1)

    norm2 = np.sum(
        X2 * X2,
        axis=1
    ).reshape(1, -1)

    distance = (
        norm1 + norm2 - 2.0 * (X1 @ X2.T)
    )

    np.maximum(
        distance,
        0,
        out=distance
    )

    return np.exp(
        -gamma * distance
    ).astype(np.float32)


# =========================================================
# 12. MANUAL RBF SVM OVO PREDICTION
# Mengikuti predict_rbf_ovo() pada notebook.
# =========================================================

def predict_rbf_ovo(
    model_data: dict,
    X: np.ndarray
):

    X = np.asarray(
        X,
        dtype=np.float32
    )

    classes = np.asarray(
        model_data["classes"]
    )

    gamma = float(
        model_data["gamma"]
    )

    votes = np.zeros(
        (len(X), len(classes)),
        dtype=np.int32
    )

    confidence = np.zeros(
        (len(X), len(classes)),
        dtype=np.float64
    )

    for classifier in model_data["models"]:

        K = rbf_kernel(
            X,
            classifier["support_vectors"],
            gamma
        )

        decision = (
            K @ np.asarray(
                classifier["dual_coef"],
                dtype=np.float32
            )
            + classifier["bias"]
        )

        idx_i = np.where(
            classes == classifier["class_i"]
        )[0][0]

        idx_j = np.where(
            classes == classifier["class_j"]
        )[0][0]

        positive = decision >= 0
        negative = ~positive

        votes[positive, idx_j] += 1
        votes[negative, idx_i] += 1

        confidence[:, idx_j] += decision
        confidence[:, idx_i] -= decision

    # Aturan pemecah seri sama dengan notebook.
    scores = votes.astype(np.float64) + (
        confidence / (
            np.max(
                np.abs(confidence),
                axis=1,
                keepdims=True
            ) + 1e-12
        )
    ) * 1e-6

    predictions = classes[
        np.argmax(scores, axis=1)
    ]

    return predictions, votes


# =========================================================
# 13. CLASS LABEL MAPPING
# =========================================================

def get_class_name(encoded_label: Any) -> str:

    try:
        encoded_index = int(encoded_label)

    except (TypeError, ValueError):

        raise ValueError(
            f"Label prediksi tidak valid: {encoded_label}"
        )

    if (
        encoded_index < 0
        or encoded_index >= len(class_names)
    ):

        raise ValueError(
            f"Indeks kelas di luar rentang: {encoded_index}"
        )

    return str(
        class_names[encoded_index]
    )


# =========================================================
# 14. API ENDPOINTS
# =========================================================

@app.get("/")
def home():

    return {
        "message": "Rice Leaf Disease API is running",
        "status": "success",
        "model": bundle["model_type"],
        "algorithm": "Manual RBF SVM One-vs-One",
        "feature_names": feature_names,
        "total_features": EXPECTED_FEATURES,
        "classes": class_names,
        "image_size": IMAGE_SIZE
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": True,
        "model_type": bundle["model_type"],
        "total_features": EXPECTED_FEATURES
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    try:

        filename = file.filename or ""

        extension = Path(
            filename
        ).suffix.lower()

        if extension not in IMAGE_EXTENSIONS:

            raise HTTPException(
                status_code=400,
                detail=(
                    "Format gambar harus JPG, "
                    "JPEG, PNG, atau WEBP."
                )
            )

        contents = await file.read(
            MAX_FILE_SIZE + 1
        )

        if len(contents) > MAX_FILE_SIZE:

            raise HTTPException(
                status_code=413,
                detail="Ukuran gambar melebihi 10 MB."
            )

        if not contents:

            raise HTTPException(
                status_code=400,
                detail="File gambar kosong."
            )

        logger.info(
            "Prediction request: %s",
            filename
        )

        # 1. Preprocessing
        image = preprocess_image(
            contents
        )

        # 2. Feature extraction
        features = extract_combined_features(
            image
        )

        # 3. Scaling menggunakan scaler final.
        scaled_features = scaler.transform(
            features
        ).astype(np.float32)

        if not np.isfinite(scaled_features).all():

            raise ValueError(
                "Hasil scaling mengandung NaN atau infinity."
            )

        # 4. Prediksi Manual RBF SVM OVO.
        predictions, votes = predict_rbf_ovo(
            model,
            scaled_features
        )

        encoded_prediction = predictions[0]

        prediction_name = get_class_name(
            encoded_prediction
        )

        vote_result = votes[0]

        total_votes = len(
            model["models"]
        )

        winning_index = int(
            encoded_prediction
        )

        winning_votes = int(
            vote_result[winning_index]
        )

        voting_percentage = round(
            winning_votes / total_votes * 100,
            2
        )

        class_percentages = {
            str(class_names[index]): round(
                int(vote_result[index]) /
                total_votes * 100,
                2
            )
            for index in range(len(class_names))
        }

        logger.info(
            "Prediction successful: %s",
            prediction_name
        )

        return {
            "status": "success",
            "prediction": prediction_name,
            "class_index": int(encoded_prediction),
            "votes": winning_votes,
            "total_votes": total_votes,
            "voting_percentage": voting_percentage,
            "class_percentages": class_percentages,
            "feature_names": feature_names,
            "total_features": EXPECTED_FEATURES
        }

    except HTTPException:
        raise

    except Exception as error:

        logger.error(
            "Prediction failed: %s",
            str(error)
        )

        logger.error(
            traceback.format_exc()
        )

        raise HTTPException(
            status_code=500
        )
    