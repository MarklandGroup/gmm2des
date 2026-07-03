import os
import importlib
from pathlib import Path

# Import all models
models_dir = os.path.dirname(os.path.abspath(__file__))
model_files = [
    filename.stem for filename in Path(models_dir).glob("*.py") if not filename.stem.startswith("_")
]
for model_file in model_files:
    importlib.import_module(f"gmm2des.model.{model_file}")
