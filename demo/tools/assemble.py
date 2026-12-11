# Rééchantillonne les images du screencast à 30 i/s exactement (d'après leurs horodatages réels) et encode la vidéo.
#   python assemble.py <dossier frames> <vidéo de sortie> [instants de contrôle en s...]
import bisect
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg

FPS = 30
frames, out = Path(sys.argv[1]), Path(sys.argv[2])
ts = json.loads((frames / "timestamps.json").read_text())   # n images + l'heure de fin
n = len(ts) - 1
t0, length = ts[0], ts[-1] - ts[0]
seq = frames / "seq"
shutil.rmtree(seq, ignore_errors=True)
seq.mkdir()
for k in range(int(length * FPS)):
    i = min(bisect.bisect_right(ts, t0 + k / FPS, 0, n) - 1, n - 1)   # dernière image affichée à cet instant
    os.link(frames / f"{max(i, 0):05d}.jpg", seq / f"{k:06d}.jpg")
ff = imageio_ffmpeg.get_ffmpeg_exe()
subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(seq / "%06d.jpg"),
                "-vf", "format=yuv420p", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
                "-movflags", "+faststart", str(out)], check=True)
shutil.rmtree(seq)
for t in sys.argv[3:]:
    subprocess.run([ff, "-y", "-loglevel", "error", "-ss", t, "-i", str(out), "-frames:v", "1", "-vf", "scale=960:-1",
                    str(out.parent / f"check_{t}.jpg")], check=True)
print(out, round(out.stat().st_size / 1e6, 1), "MB,", round(length, 1), "s")
