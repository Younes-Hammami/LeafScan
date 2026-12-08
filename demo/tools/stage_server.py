# Sert la vraie appli LeafScan + une "scène" 1920x1080 (téléphone + légendes) pour enregistrer la démo.
import sys
from pathlib import Path

root = Path(sys.argv[1])
here = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "web"))
import server  # noqa: E402  (charge le modèle 5 cultures)
from flask import send_file, send_from_directory  # noqa: E402


@server.app.get("/stage")
def stage():
    return send_from_directory(here, "stage.html")


@server.app.get("/fig/<name>")
def fig(name):
    allowed = {"retention.png": root / "results/multicrop/multicrop_retention.png"}
    return send_file(allowed[name])


server.app.run(host="127.0.0.1", port=5098, threaded=True)
