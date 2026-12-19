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
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

# CONFIGURATION

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("padi-api")

BASE_DIR = Path(__file__).resolve().parent
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

# Bisa diatur pada Vercel > Project > Settings > Environment Variables.
# Contoh: MODEL_PATH=padi_svm_bundle.pkl
MODEL_PATH_ENV = os.getenv("MODEL_PATH")

if MODEL_PATH_ENV:
    candidate = Path(MODEL_PATH_ENV)
    MODEL_PATH = candidate if candidate.is_absolute() else BASE_DIR / candidate
else:
    # Nama file hasil export pada cell 49 notebook terbaru.
    MODEL_PATH = BASE_DIR / "padi_svm_bundle.pkl"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# Parameter preprocessing/fitur yang digunakan notebook.
GLCM_DISTANCES = [1, 2, 4]
GLCM_ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
LBP_P = 8
LBP_R = 1

# MODEL LOADER

def load_model_bundle(model_path: Path) -> dict[str, Any]:
    if not model_path.is_file():
        raise FileNotFoundError(
            f"File model tidak ditemukan: {model_path}. "
            "Pastikan padi_svm_bundle.pkl hasil export notebook "
            "berada satu folder dengan app.py dan ikut di-push ke GitHub."
        )

    logger.info("Loading model from: %s", model_path)

    # Hanya load pickle dari file model milik sendiri/tepercaya.
    with model_path.open("rb") as file:
        bundle = pickle.load(file)

    required_bundle_keys = {
        "model",
        "scaler",
        "feature_names",
        "glcm_props",
        "n_features",
        "classes",
        "image_size",
        "C",
        "gamma",
        "model_type",
    }

    missing_keys = required_bundle_keys.difference(bundle.keys())
    if missing_keys:
        raise ValueError(
            f"Format bundle tidak sesuai notebook terbaru. "
            f"Key yang hilang: {sorted(missing_keys)}"
        )

    model_data = bundle["model"]
    scaler = bundle["scaler"]
    glcm_props = list(bundle["glcm_props"])
    n_features = int(bundle["n_features"])
    class_names = list(bundle["classes"])

    if not isinstance(model_data, dict):
        raise TypeError("Isi bundle['model'] harus berupa dictionary.")

    required_model_keys = {"classes", "gamma", "C", "models"}
    missing_model_keys = required_model_keys.difference(model_data.keys())
    if missing_model_keys:
        raise ValueError(
            f"Struktur model manual SVM tidak lengkap: {sorted(missing_model_keys)}"
        )

    if not glcm_props:
        raise ValueError("glcm_props kosong. Periksa hasil seleksi GLCM di notebook.")

    allowed_glcm_props = {"contrast", "correlation", "energy", "homogeneity"}
    invalid_props = set(glcm_props).difference(allowed_glcm_props)
    if invalid_props:
        raise ValueError(f"Properti GLCM tidak dikenal: {sorted(invalid_props)}")

    # Notebook: HSV 30 + GLCM 6 per properti terpilih + LBP 10.
    calculated_feature_count = 30 + (6 * len(glcm_props)) + 10

    if n_features != calculated_feature_count:
        raise ValueError(
            f"Jumlah fitur dalam bundle tidak konsisten. "
            f"Bundle={n_features}, berdasarkan glcm_props={calculated_feature_count}."
        )

    if not hasattr(scaler, "n_features_in_"):
        raise ValueError("Scaler dalam bundle tidak memiliki n_features_in_.")

    if int(scaler.n_features_in_) != n_features:
        raise ValueError(
            f"Scaler mengharapkan {scaler.n_features_in_} fitur, "
            f"tetapi bundle menyatakan {n_features}."
        )

    model_classes = np.asarray(model_data["classes"])
    expected_classifier_count = len(model_classes) * (len(model_classes) - 1) // 2

    if len(class_names) != len(model_classes):
        raise ValueError(
            "Jumlah nama kelas pada bundle tidak sama dengan jumlah kelas model."
        )

    if len(model_data["models"]) != expected_classifier_count:
        raise ValueError(
            f"Jumlah classifier OVO tidak sesuai. "
            f"Diharapkan {expected_classifier_count}, "
            f"ditemukan {len(model_data['models'])}."
        )

    # Pastikan support vector sesuai dimensi fitur model.
    for index, classifier in enumerate(model_data["models"]):
        for key in ("class_i", "class_j", "support_vectors", "dual_coef", "bias"):
            if key not in classifier:
                raise ValueError(
                    f"Key '{key}' tidak ditemukan pada classifier OVO ke-{index}."
                )

        support_vectors = np.asarray(classifier["support_vectors"])
        dual_coef = np.asarray(classifier["dual_coef"]).reshape(-1)

        if support_vectors.ndim != 2 or support_vectors.shape[1] != n_features:
            raise ValueError(
                f"Dimensi support vector classifier {index} salah: "
                f"{support_vectors.shape}; seharusnya (*, {n_features})."
            )

        if support_vectors.shape[0] != dual_coef.size:
            raise ValueError(
                f"Jumlah support vector dan dual coefficient tidak cocok "
                f"pada classifier {index}."
            )

    bundle["_glcm_props_runtime"] = glcm_props

    logger.info("Model loaded successfully.")
    logger.info("Model type: %s", bundle["model_type"])
    logger.info("Classes: %s", class_names)
    logger.info("GLCM properties selected: %s", glcm_props)
    logger.info("Total features: %s", n_features)
    logger.info("Image size: %s", bundle["image_size"])
    logger.info("OVO classifiers: %s", len(model_data["models"]))

    return bundle


bundle = load_model_bundle(MODEL_PATH)

model = bundle["model"]
scaler = bundle["scaler"]
class_names = list(bundle["classes"])
glcm_props = bundle["_glcm_props_runtime"]
EXPECTED_FEATURES = int(bundle["n_features"])
IMAGE_SIZE = int(bundle["image_size"])

# FASTAPI

app = FastAPI(
    title="Rice Leaf Disease Classification API",
    description=(
        "Klasifikasi penyakit daun padi menggunakan HSV, GLCM, LBP, "
        "StandardScaler, dan Manual RBF SVM One-vs-One."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# IMAGE CONVERSION / PREPROCESSING
# Mengikuti notebook:
# BGR image -> RGB -> resize 128x128 -> float32 / 255.

def to_uint8_rgb(image: np.ndarray) -> np.ndarray:
    """
    Sama dengan helper to_uint8_rgb pada notebook.
    Menerima citra RGB uint8 atau float 0..1.
    """
    if image.dtype != np.uint8:
        image = np.asarray(image)

        if image.size and float(np.max(image)) <= 1.0:
            image = image * 255.0

        image = np.clip(image, 0, 255).astype(np.uint8)

    return image


def preprocess_image(contents: bytes) -> np.ndarray:
    if not contents:
        raise ValueError("File gambar kosong.")

    image_array = np.frombuffer(contents, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("Gambar tidak dapat dibaca. Gunakan JPG, PNG, atau WEBP.")

    # Sama dengan preprocessing notebook: BGR -> RGB.
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Sama dengan IMG_SIZE pada notebook.
    image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))

    # Sama dengan normalisasi pada notebook.
    image = image.astype("float32") / 255.0

    return image


# HSV FEATURE EXTRACTION
# 30 fitur:
# - 3 channel x mean/std = 6
# - 3 channel x 8 histogram bin = 24

def extract_hsv_features(image: np.ndarray) -> np.ndarray:
    # Notebook memanggil extract_hsv_features pada citra uint8 RGB.
    image_uint8 = to_uint8_rgb(image)
    hsv = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2HSV)

    features = []

    for channel in range(3):
        channel_data = hsv[:, :, channel]
        features.append(np.mean(channel_data))
        features.append(np.std(channel_data))

    for channel in range(3):
        hist_range = [0, 180] if channel == 0 else [0, 256]

        hist = cv2.calcHist(
            [hsv],
            [channel],
            None,
            [8],
            hist_range,
        )

        hist = hist.flatten()
        hist = hist / (hist.sum() + 1e-8)
        features.extend(hist)

    return np.asarray(features, dtype=np.float32)

# GLCM FEATURE EXTRACTION
# Setiap properti menghasilkan 6 fitur:
# 3 jarak x (mean 4 sudut, std 4 sudut).
# Properti yang digunakan dibaca dari bundle hasil notebook.

def extract_glcm_by_prop(image: np.ndarray) -> dict[str, np.ndarray]:
    image_uint8 = to_uint8_rgb(image)
    gray = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2GRAY)
    gray_quantized = (gray // 8).astype(np.uint8)

    glcm = graycomatrix(
        gray_quantized,
        distances=GLCM_DISTANCES,
        angles=GLCM_ANGLES,
        levels=32,
        symmetric=True,
        normed=True,
    )

    output = {}

    for prop in glcm_props:
        values = graycoprops(glcm, prop)

        # values berbentuk (3 jarak, 4 sudut).
        # Susunan sama dengan notebook:
        # mean dan std untuk tiap jarak.
        output[prop] = np.column_stack(
            [values.mean(axis=1), values.std(axis=1)]
        ).ravel().astype(np.float32)

    return output

# LBP FEATURE EXTRACTION
# P=8, R=1, uniform, histogram 10 bin.

def extract_lbp_features(image: np.ndarray) -> np.ndarray:
    image_uint8 = to_uint8_rgb(image)
    gray = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2GRAY)

    lbp_image = local_binary_pattern(
        gray,
        LBP_P,
        LBP_R,
        method="uniform",
    )

    n_bins = LBP_P + 2

    histogram, _ = np.histogram(
        lbp_image.ravel(),
        bins=np.arange(0, n_bins + 1),
        range=(0, n_bins),
    )

    histogram = histogram.astype(np.float32)
    histogram = histogram / (histogram.sum() + 1e-8)

    return histogram

# FEATURE COMBINATION
# Urutan HARUS sama dengan notebook:
# HSV -> setiap GLCM property terpilih -> LBP.

def extract_combined_features(image: np.ndarray) -> np.ndarray:
    hsv_features = extract_hsv_features(image)
    glcm_features = extract_glcm_by_prop(image)
    lbp_features = extract_lbp_features(image)

    combined = np.concatenate(
        [hsv_features]
        + [glcm_features[prop] for prop in glcm_props]
        + [lbp_features]
    ).astype(np.float32)

    if combined.shape[0] != EXPECTED_FEATURES:
        raise ValueError(
            f"Jumlah fitur hasil ekstraksi tidak cocok. "
            f"Model membutuhkan {EXPECTED_FEATURES}, "
            f"API menghasilkan {combined.shape[0]}."
        )

    return combined.reshape(1, -1)

# RBF KERNEL
# Disamakan dengan fungsi rbf_kernel pada notebook.

def rbf_kernel(X1: np.ndarray, X2: np.ndarray, gamma: float) -> np.ndarray:
    X1 = np.asarray(X1, dtype=np.float32)
    X2 = np.asarray(X2, dtype=np.float32)

    norm1 = np.sum(X1 * X1, axis=1).reshape(-1, 1)
    norm2 = np.sum(X2 * X2, axis=1).reshape(1, -1)

    distance = norm1 + norm2 - 2.0 * (X1 @ X2.T)
    np.maximum(distance, 0, out=distance)

    return np.exp(-gamma * distance).astype(np.float32)


# OVO DECISION / TIE BREAKING
# Disalin mengikuti aturan ovo_decide pada notebook.

def ovo_decide(
    votes: np.ndarray,
    duel: dict,
    margin: np.ndarray,
) -> tuple[int, str]:
    tied = np.where(votes == votes.max())[0]

    if len(tied) == 1:
        return int(tied[0]), "suara terbanyak"

    if len(tied) == 2:
        a, b = sorted(tied)
        return int(duel[(a, b)]), "seri 2 kelas -> hasil duel langsung"

    wins = {int(class_index): 0 for class_index in tied}

    for (i, j), winner in duel.items():
        if i in wins and j in wins:
            wins[winner] += 1

    top = max(wins.values())
    best = [class_index for class_index in wins if wins[class_index] == top]

    if len(best) == 1:
        return (
            int(best[0]),
            "seri 3+ kelas -> menang terbanyak antar kelas yang seri",
        )

    winner = max(best, key=lambda class_index: margin[class_index])
    return int(winner), "masih seri -> margin total terbesar"

# MANUAL RBF SVM OVO PREDICTION
# Logika prediksi mengikuti predict_rbf_ovo pada notebook.

def predict_rbf_ovo(model_data: dict, X: np.ndarray) -> tuple[np.ndarray, list]:
    X = np.asarray(X, dtype=np.float32)

    if X.ndim != 2 or X.shape[1] != EXPECTED_FEATURES:
        raise ValueError(
            f"Input prediksi harus berbentuk (n_samples, {EXPECTED_FEATURES}), "
            f"diterima {X.shape}."
        )

    classes = np.asarray(model_data["classes"])
    number_of_classes = len(classes)
    gamma = float(model_data["gamma"])

    class_index = {class_value: index for index, class_value in enumerate(classes)}

    predictions = []
    traces = []

    for sample in X:
        sample = sample.reshape(1, -1)

        votes = np.zeros(number_of_classes, dtype=int)
        margin = np.zeros(number_of_classes, dtype=np.float64)
        duel = {}

        for classifier in model_data["models"]:
            i = class_index[classifier["class_i"]]
            j = class_index[classifier["class_j"]]

            kernel = rbf_kernel(
                sample,
                classifier["support_vectors"],
                gamma,
            )

            decision = (
                kernel @ np.asarray(classifier["dual_coef"], dtype=np.float32)
                + float(classifier["bias"])
            ).item()

            # Sesuai notebook:
            # decision >= 0 memilih class_j, selain itu class_i.
            winner = j if decision >= 0 else i

            votes[winner] += 1
            duel[(i, j)] = winner

            margin[j] += decision
            margin[i] -= decision

        winner_index, rule = ovo_decide(votes, duel, margin)

        # Notebook mengembalikan label encoded, bukan posisi array.
        predictions.append(classes[winner_index])

        traces.append(
            {
                "votes": votes.copy(),
                "margin": margin.copy(),
                "rule": rule,
            }
        )

    return np.asarray(predictions), traces

# CLASS LABEL MAPPING
# Model notebook memakai LabelEncoder.
# Bundle["classes"] menyimpan nama kelas dalam urutan encoder.

def get_class_name(encoded_label: Any) -> str:
    try:
        encoded_index = int(encoded_label)
    except (TypeError, ValueError):
        raise ValueError(
            f"Label hasil model bukan integer LabelEncoder: {encoded_label!r}"
        )

    if encoded_index < 0 or encoded_index >= len(class_names):
        raise ValueError(
            f"Label hasil model di luar rentang kelas: {encoded_index}"
        )

    return str(class_names[encoded_index])

# API ENDPOINTS

@app.get("/")
def home():
    return {
        "message": "Rice Leaf Disease API is running",
        "status": "success",
        "model": bundle["model_type"],
        "classes": class_names,
        "feature_names": bundle["feature_names"],
        "glcm_properties": glcm_props,
        "total_features": EXPECTED_FEATURES,
        "image_size": IMAGE_SIZE,
        "algorithm": "Manual RBF SVM One-vs-One (SMO)",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True,
        "model_type": bundle["model_type"],
        "total_features": EXPECTED_FEATURES,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        filename = file.filename or ""
        extension = Path(filename).suffix.lower()

        if extension not in IMAGE_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail="Format gambar harus JPG, JPEG, PNG, atau WEBP.",
            )

        contents = await file.read(MAX_FILE_SIZE + 1)

        if len(contents) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Ukuran gambar melebihi batas 10 MB.",
            )

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="File gambar kosong.",
            )

        logger.info("Prediction request received: %s", filename)

        # 1. Preprocessing
        image = preprocess_image(contents)
        logger.info("Preprocessed image shape: %s", image.shape)

        # 2. Feature extraction
        features = extract_combined_features(image)
        logger.info("Extracted feature shape: %s", features.shape)

        # 3. Scaling menggunakan scaler hasil training.
        scaled_features = scaler.transform(features).astype(np.float32)

        if not np.isfinite(scaled_features).all():
            raise ValueError("Hasil StandardScaler mengandung NaN atau infinity.")

        # 4. Manual RBF SVM OVO prediction.
        encoded_predictions, traces = predict_rbf_ovo(model, scaled_features)
        encoded_prediction = encoded_predictions[0]
        prediction_name = get_class_name(encoded_prediction)

        trace = traces[0]
        votes = trace["votes"]
        total_votes = int(len(model["models"]))

        class_percentages = {
            str(class_names[index]): round(
                float(votes[index] / total_votes * 100.0), 2
            )
            for index in range(len(class_names))
        }

        winning_index = int(encoded_prediction)
        winning_votes = int(votes[winning_index])
        voting_percentage = round(
            float(winning_votes / total_votes * 100.0), 2
        )

        logger.info(
            "Prediction successful: %s | votes=%s/%s | rule=%s",
            prediction_name,
            winning_votes,
            total_votes,
            trace["rule"],
        )

        return {
            "status": "success",
            "prediction": prediction_name,
            "class_index": int(encoded_prediction),
            "votes": winning_votes,
            "total_votes": total_votes,
            "voting_percentage": voting_percentage,
            "class_percentages": class_percentages,
            "voting_rule": trace["rule"],
            "feature_names": bundle["feature_names"],
            "total_features": EXPECTED_FEATURES,
        }

    except HTTPException:
        raise

    except Exception as error:
        logger.error("Prediction failed: %s", str(error))
        logger.error(traceback.format_exc())

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}",
        )

    finally:
        await file.close()
