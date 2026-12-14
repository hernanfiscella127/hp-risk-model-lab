import sys
from pathlib import Path

# Los tests importan el paquete y los scripts de la carpeta del laboratorio sin instalarlos.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
