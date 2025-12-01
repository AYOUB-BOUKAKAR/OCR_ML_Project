# download_model.py
from huggingface_hub import snapshot_download
import sys

# Nom du modèle exact
model_id = "Qwen/Qwen2-VL-2B-Instruct"

print(f"--- Démarrage du téléchargement optimisé pour : {model_id} ---")
print("Si le téléchargement coupe, relancez simplement ce script : il reprendra là où il s'est arrêté.")

try:
    # snapshot_download gère automatiquement les barres de progression et le cache
    path = snapshot_download(repo_id=model_id)
    print("\n✅ TÉLÉCHARGEMENT TERMINÉ AVEC SUCCÈS !")
    print(f"Le modèle est stocké ici : {path}")

except Exception as e:
    print(f"\n❌ Erreur : {e}")
    sys.exit(1)