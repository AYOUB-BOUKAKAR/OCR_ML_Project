# src/ocr_engine.py
import torch
from transformers import Qwen2VLForConditionalGeneration, Qwen2VLProcessor
from PIL import Image
import os
import sys


class OCREngine:
    def __init__(self):
        self.model_name = "Qwen/Qwen2-VL-2B-Instruct"

        # --- 1. CONFIGURATION HARDWARE (GPU vs CPU) ---
        if torch.cuda.is_available():
            self.device = "cuda"
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            print(f"[HARDWARE] GPU détecté : {torch.cuda.get_device_name(0)}")
            print(f"[CONFIG] Mode Accéléré activé ({self.dtype}).")
        else:
            self.device = "cpu"
            self.dtype = torch.float32
            print("[HARDWARE] GPU non détecté. Passage en mode CPU (Lent).")

        print(f"[INFO] Chargement du modèle {self.model_name}...")

        try:
            # --- 2. CHARGEMENT DU MODELE ---
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True,
            )

            self.model.to(self.device)

            # Processor = tokenisation + vision encoder
            self.processor = Qwen2VLProcessor.from_pretrained(self.model_name)

            self.model.eval()
            print("[SUCCESS] Moteur OCR prêt à l'emploi.")

        except Exception as e:
            print(f"[CRITIQUE] Erreur au chargement : {e}")
            sys.exit(1)

    def extract_text(self, image_path: str) -> str:
        if not os.path.exists(image_path):
            return "Erreur : Fichier introuvable."

        try:
            image = Image.open(image_path)

            # Prompt OCR dédié
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": "Transcribe exactly all the text in this image, line by line."}
                    ],
                }
            ]

            # Template chat
            text_prompt = self.processor.apply_chat_template(
                conversation,
                add_generation_prompt=True
            )

            # Préparation inputs multimodal
            inputs = self.processor(
                text=[text_prompt],
                images=[image],
                return_tensors="pt"
            ).to(self.device)

            # Génération = OCR
            with torch.no_grad():
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=1024,
                    do_sample=False  # déterministe = parfait pour OCR
                )

            # --- 🔥 Décodage FIXÉ (sans découper les tokens !) ---
            decoded = self.processor.batch_decode(
                output_ids,
                skip_special_tokens=True
            )

            if self.device == "cuda":
                torch.cuda.empty_cache()

            return decoded[0]

        except Exception as e:
            return f"[ERREUR INFERENCE] {str(e)}"


# --- Mode ligne de commande ---
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage : python src/ocr_engine.py <chemin_image>")
        sys.exit(1)

    ocr = OCREngine()

    print(f"\n--- Analyse de : {sys.argv[1]} ---")
    result = ocr.extract_text(sys.argv[1])

    print("\n" + "=" * 40)
    print(result)
    print("=" * 40)