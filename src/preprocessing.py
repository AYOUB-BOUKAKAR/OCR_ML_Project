# src/preprocessing.py
import cv2
import numpy as np
import os
import sys
from pathlib import Path


def load_image(path: str) -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image introuvable : {path}")
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Impossible de lire l'image : {path}")
    return img


def to_grayscale(img: np.ndarray) -> np.ndarray:
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def smart_invert(img: np.ndarray) -> np.ndarray:
    """
    Détecte si l'image est sur fond noir (Mode Sombre) et l'inverse.
    Les OCR préfèrent le texte NOIR sur fond BLANC.
    """
    # Calcul de la luminosité moyenne
    mean_brightness = np.mean(img)

    # Si la moyenne est basse (< 127), c'est probablement un fond sombre
    if mean_brightness < 127:
        print("[INFO] Fond sombre détecté -> Inversion des couleurs.")
        return cv2.bitwise_not(img)
    return img


def enhance_contrast(img: np.ndarray) -> np.ndarray:
    # CLAHE doux pour ne pas brûler les blancs
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)


def preprocess_pipeline(path: str, save_path: str = None) -> str:
    # 1. Chargement
    img = load_image(path)

    # 2. Pipeline Optimisé
    gray = to_grayscale(img)

    # ÉTAPE CRUCIALE : On inverse si c'est du mode sombre
    inverted = smart_invert(gray)

    # On améliore le contraste sur l'image inversée
    contrast = enhance_contrast(inverted)

    # Note : On a retiré le 'denoise' (flou) qui cassait le texte numérique

    # 3. Sauvegarde
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        cv2.imwrite(save_path, contrast)
        return save_path
    return path


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/preprocessing.py <chemin_image>")
        sys.exit(1)

    input_path = sys.argv[1]

    project_root = Path(__file__).resolve().parent.parent
    output_dir = project_root / "data" / "images"

    filename = Path(input_path).stem + "_processed.png"
    final_path = output_dir / filename

    try:
        saved_file = preprocess_pipeline(input_path, save_path=str(final_path))
        print(f"[SUCCES] Image sauvegardée : {saved_file}")
    except Exception as e:
        print(f"[ERREUR] {e}")