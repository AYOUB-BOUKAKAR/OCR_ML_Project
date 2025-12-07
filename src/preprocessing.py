# src/preprocessing.py
import cv2
import numpy as np
import os
from pathlib import Path


def load_image(path: str) -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image introuvable : {path}")

    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Impossible de lire l'image : {path}")

    return img


def to_grayscale(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def detect_dark_mode(gray: np.ndarray) -> bool:
    """
    Renvoie True si l'image semble être un screenshot avec fond sombre.
    """
    brightness = np.mean(gray)
    text_pixels = np.mean(gray[gray < 200]) if np.any(gray < 200) else brightness
    dark_mode = brightness < 130 and text_pixels < 100

    if dark_mode:
        print("[PREPROC] Mode sombre détecté.")

    return dark_mode


def smart_invert(gray: np.ndarray, force: bool = False) -> np.ndarray:
    """
    Inversion intelligente, seulement si nécessaire.
    """
    if force:
        print("[PREPROC] Inversion forcée activée.")
        return cv2.bitwise_not(gray)

    if detect_dark_mode(gray):
        print("[PREPROC] Inversion automatique (Dark Mode).")
        return cv2.bitwise_not(gray)

    return gray


def denoise_image(gray: np.ndarray) -> np.ndarray:
    """
    Denoising doux (préserve les détails d’OCR).
    """
    return cv2.bilateralFilter(gray, d=7, sigmaColor=50, sigmaSpace=50)


def adaptive_contrast(gray: np.ndarray) -> np.ndarray:
    """
    CLAHE appliqué seulement si l'image est vraiment fade.
    Empêche les effets verts/bleus fluo.
    """
    std = np.std(gray)

    if std < 40:
        print("[PREPROC] Contraste faible détecté → activation de CLAHE.")
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray)

    print("[PREPROC] Contraste OK → CLAHE désactivé.")
    return gray


def adaptive_sharpen(gray: np.ndarray) -> np.ndarray:
    """
    Sharpen appliqué seulement si les bords sont faibles.
    """
    edges = cv2.Canny(gray, 50, 150)
    edge_density = np.mean(edges)

    if edge_density < 10:
        print("[PREPROC] Netteté faible → sharpen activé.")
        kernel = np.array([[0, -1, 0],
                           [-1, 5, -1],
                           [0, -1, 0]])
        return cv2.filter2D(gray, -1, kernel)

    print("[PREPROC] Netteté suffisante → sharpen désactivé.")
    return gray


def preprocess_pipeline(path: str, save_path: str = None) -> str:
    print("\n===== PREPROCESSING START =====")

    # 1. Chargement
    img = load_image(path)
    print("[1] Image chargée.")

    # 2. Gris
    gray = to_grayscale(img)
    print("[2] Conversion en niveaux de gris OK.")

    # 3. Inversion intelligente
    inverted = smart_invert(gray)
    print("[3] Inversion intelligente OK.")

    # 4. Denoising
    denoised = denoise_image(inverted)
    print("[4] Réduction du bruit OK.")

    # 5. Contraste adaptatif
    contrast = adaptive_contrast(denoised)
    print("[5] Amélioration du contraste OK.")

    # 6. Sharpen adaptatif
    final = adaptive_sharpen(contrast)
    print("[6] Sharpening OK.")

    # 7. Sauvegarde
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        cv2.imwrite(save_path, final)
        print(f"[7] Image sauvegardée : {save_path}")
        print("===== PREPROCESSING END =====\n")
        return save_path

    print("===== PREPROCESSING END =====\n")
    return path


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python src/preprocessing.py <image>")
        exit(1)

    input_path = sys.argv[1]
    output_path = Path("data/images") / (Path(input_path).stem + "_processed.png")

    preprocess_pipeline(input_path, str(output_path))
