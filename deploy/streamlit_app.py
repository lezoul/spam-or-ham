"""Point d'entrée pour Streamlit Community Cloud.

Community Cloud lit les dépendances dans ce dossier (deploy/requirements.txt, version légère
sans PyTorch) puis lance ce fichier depuis la racine du dépôt. On ajoute la racine au chemin
Python pour pouvoir importer `src`, puis on exécute l'application normale (app.py).
"""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
