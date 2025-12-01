# src/ocr_engine.py
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from PIL import Image
import os
import sys


class OCREngine:
    def __init__(self):
        # Modèle stable et compatible Windows pour l'OCR Manuscrit
        self.model_name = "Qwen/Qwen2-VL-2B-Instruct"
        print(f"[INFO] Initialisation du moteur OCR ({self.model_name})...")
        print("[INFO] Si c'est le premier lancement, le téléchargement peut prendre quelques minutes.")

        # Sécurité : On force le CPU pour éviter les erreurs de mémoire GPU sur portable
        self.device = "cpu"

        try:
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=torch.float32,
                device_map="cpu"
            )
            self.processor = AutoProcessor.from_pretrained(self.model_name)
            self.model.eval()
            print("[INFO] Moteur OCR chargé et prêt.")
        except Exception as e:
            print(f"[ERREUR CRITIQUE] Impossible de charger le modèle : {e}")
            sys.exit(1)

    def extract_text(self, image_path: str) -> str:
        """Extrait le texte manuscrit d'une image donnée."""
        if not os.path.exists(image_path):
            return "Erreur : Fichier introuvable."

        try:
            image = Image.open(image_path)

            # Prompt optimisé pour la lecture de texte manuscrit
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text",
                         "text": "Read the handwritten text in this image line by line. Output only the text."}
                    ],
                }
            ]

            # Préparation des données pour le modèle
            text_prompt = self.processor.apply_chat_template(conversation, add_generation_prompt=True)
            inputs = self.processor(
                text=[text_prompt],
                images=[image],
                padding=True,
                return_tensors="pt"
            ).to(self.device)

            # Génération du texte
            with torch.no_grad():
                output_ids = self.model.generate(**inputs, max_new_tokens=512)

            # Décodage de la réponse
            generated_ids = [
                output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, output_ids)
            ]
            output_text = self.processor.batch_decode(generated_ids[0], skip_special_tokens=True,
                                                      clean_up_tokenization_spaces=True)

            return output_text[0]

        except Exception as e:
            return f"[ERREUR INFERENCE] {str(e)}"


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage : python src/ocr_engine.py <chemin_image_traitee>")
        sys.exit(1)

    ocr = OCREngine()
    print("\n--- Début de l'analyse OCR ---")
    resultat = ocr.extract_text(sys.argv[1])

    print("\n" + "=" * 40)
    print("RÉSULTAT DU TEXTE :")
    print("=" * 40)
    print(resultat)
    print("=" * 40)