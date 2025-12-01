# src/preprocessing.py
import cv2
import numpy as np
import os
import sys
from pathlib import Path


def load_image(path: str) -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image introuvable : {path}")
    # Lecture en couleur
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Impossible de lire l'image (fichier corrompu ?) : {path}")
    return img


def to_grayscale(img: np.ndarray) -> np.ndarray:
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def enhance_contrast(img: np.ndarray) -> np.ndarray:
    # CLAHE est meilleur que l'égalisation simple pour le texte
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return clahe.apply(gray)
    return clahe.apply(img)


def denoise(img: np.ndarray) -> np.ndarray:
    return cv2.medianBlur(img, 3)


def deskew(img: np.ndarray) -> np.ndarray:
    # Correction d'inclinaison
    coords = np.column_stack(np.where(img > 0))
    # S'il n'y a pas assez de pixels, on renvoie l'image telle quelle
    if coords.shape[0] < 10: return img

    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    # Si l'angle est minime, inutile de tourner
    if abs(angle) < 0.5: return img

    (h, w) = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def preprocess_pipeline(path: str, save_path: str = None) -> str:
    # 1. Pipeline de traitement
    img = load_image(path)
    gray = to_grayscale(img)
    contrast = enhance_contrast(gray)
    clean = denoise(contrast)
    final = deskew(clean)

    # 2. Sauvegarde
    if save_path:
        # On s'assure que le dossier parent existe
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        cv2.imwrite(save_path, final)
        return save_path
    return path


if __name__ == "__main__":
    # Gestion des arguments CLI
    if len(sys.argv) < 2:
        print("Usage: python src/preprocessing.py <chemin_image_source>")
        sys.exit(1)

    input_path = sys.argv[1]

    # --- LOGIQUE DE CHEMIN WINDOWS ---
    # On trouve la racine du projet (le dossier parent de 'src')
    project_root = Path(__file__).resolve().parent.parent

    # On définit le dossier de sortie : ocr_ml_project/data/images
    output_dir = project_root / "data" / "images"

    # On construit le nom du fichier final
    filename = Path(input_path).stem + "_processed.png"
    final_path = output_dir / filename

    try:
        print(f"[INFO] Traitement de l'image...")
        saved_file = preprocess_pipeline(input_path, save_path=str(final_path))
        print(f"[SUCCES] Image sauvegardée ici : {saved_file}")
    except Exception as e:
        print(f"[ERREUR] {e}")