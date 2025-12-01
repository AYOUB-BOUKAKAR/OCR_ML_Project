# src/ocr_engine.py
import torch
from transformers import Qwen2VLForConditionalGeneration, Qwen2VLProcessor
from PIL import Image
import os
import sys


class OCREngine:
    def __init__(self):
        self.model_name = "Qwen/Qwen2-VL-2B-Instruct"
        print(f"[INFO] Initialisation du moteur OCR ({self.model_name})...")

        self.device = "cpu"

        try:
            # Chargement du modèle
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=torch.float32,
            )
            self.model.to(self.device)

            # --- CORRECTION : Suppression des limites de pixels manuelles ---
            # On laisse le processeur s'adapter automatiquement à la taille de l'image
            self.processor = Qwen2VLProcessor.from_pretrained(self.model_name)

            self.model.eval()
            print("[INFO] Moteur OCR prêt.")

        except Exception as e:
            print(f"[ERREUR] Chargement impossible : {e}")
            sys.exit(1)

    def extract_text(self, image_path: str) -> str:
        if not os.path.exists(image_path):
            return "Erreur : Fichier introuvable."

        try:
            image = Image.open(image_path)

            # Prompt direct pour forcer la transcription complète
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": "Transcribe the text in this image exactly."}
                    ],
                }
            ]

            text_prompt = self.processor.apply_chat_template(conversation, add_generation_prompt=True)

            inputs = self.processor(
                text=[text_prompt],
                images=[image],
                return_tensors="pt"
            ).to(self.device)

            # --- CORRECTION : do_sample=False pour un OCR strict ---
            with torch.no_grad():
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=1024,  # On augmente la limite pour être sûr
                    do_sample=False  # IMPORTANT : Pas de créativité, juste de la lecture
                )

            generated_ids = [
                output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, output_ids)
            ]
            output_text = self.processor.batch_decode(generated_ids[0], skip_special_tokens=True)

            return output_text[0]

        except Exception as e:
            return f"[ERREUR] {str(e)}"


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage : python src/ocr_engine.py <chemin_image>")
        sys.exit(1)

    ocr = OCREngine()
    print(f"\n--- Lecture de : {sys.argv[1]} ---")
    print(ocr.extract_text(sys.argv[1]))