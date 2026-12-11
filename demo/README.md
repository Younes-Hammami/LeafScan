# Vidéo de démonstration

`leafscan_demo.mp4` : démo de 2 min 26 (1080p, voix off française, voix de synthèse « Henri ») de l'application
agriculteur, enregistrée en pilotant la vraie appli (`web/`) avec le modèle 5 cultures
`models/multicrop/meta_top5pct__final.pth`.

Pour la régénérer (`tools/`), dans un venv avec `playwright`, `imageio-ffmpeg` et `edge-tts` (et Microsoft Edge installé) :
1. voix off : le texte est dans `tools/narration.json` ; `python demo\tools\tts.py <dossier audio>` (Internet requis) ;
2. `.venv\Scripts\python demo\tools\stage_server.py <racine du projet>` (sert l'appli + la scène 1920x1080 sur le port 5098) ;
3. `python demo\tools\record.py <dossier frames> <photo olive malade> <photo pomme> <photo olive saine> <dossier audio>\durations.json`
   (chaque scène dure au moins le temps de sa réplique) ;
4. `python demo\tools\assemble.py <dossier frames> muette.mp4` ;
5. `python demo\tools\mix_audio.py muette.mp4 <dossier audio> <dossier frames>\narration_marks.json demo\leafscan_demo.mp4`.

Photos utilisées : `data/olive/test/olive_peacock_spot/DSC_0103.JPG`, `data/apple/images/Train_58.jpg`,
`data/olive/test/Healthy/IMG_20190729_171504.jpg` (images de test, jamais vues à l'entraînement).
