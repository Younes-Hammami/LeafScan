# Vidéo de démonstration

`leafscan_demo.mp4` : démo de ~2 minutes (1080p, sans son) de l'application agriculteur, enregistrée en pilotant
la vraie appli (`web/`) avec le modèle 5 cultures `models/multicrop/meta_top5pct__final.pth`.

Pour la régénérer (`tools/`) :
1. `.venv\Scripts\python demo\tools\stage_server.py <racine du projet>` (sert l'appli + la scène 1920x1080 sur le port 5098) ;
2. dans un autre venv avec `playwright` et `imageio-ffmpeg` (et Microsoft Edge installé) :
   `python demo\tools\record.py <dossier frames> <photo olive malade> <photo pomme> <photo olive saine>`
   puis `python demo\tools\assemble.py <dossier frames> demo\leafscan_demo.mp4`.

Photos utilisées : `data/olive/test/olive_peacock_spot/DSC_0103.JPG`, `data/apple/images/Train_58.jpg`,
`data/olive/test/Healthy/IMG_20190729_171504.jpg` (images de test, jamais vues à l'entraînement).
