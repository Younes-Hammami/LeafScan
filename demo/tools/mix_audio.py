# Pose chaque réplique (tts.py) à son instant (narration_marks.json de record.py) et l'ajoute à la vidéo.
#   python mix_audio.py <vidéo muette> <dossier audio> <narration_marks.json> <vidéo de sortie>
import json
import re
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg

video, audio, marks, out = Path(sys.argv[1]), Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text()), sys.argv[4]
keys = list(marks)
ff = imageio_ffmpeg.get_ffmpeg_exe()
h, m, sec = re.search(r"Duration: (\d+):(\d+):([\d.]+)", subprocess.run([ff, "-i", str(video)], capture_output=True, text=True).stderr).groups()
length = int(h) * 3600 + int(m) * 60 + float(sec)
cmd = [ff, "-y", "-loglevel", "error", "-i", str(video)]
for k in keys:
    cmd += ["-i", str(audio / f"{k}.mp3")]
chains = [f"[{i + 1}:a]adelay={int(marks[k] * 1000) + 400}:all=1[a{i}]" for i, k in enumerate(keys)]  # +0,4 s : fondu du sous-titre
mix = "".join(f"[a{i}]" for i in range(len(keys))) + f"amix=inputs={len(keys)}:normalize=0:dropout_transition=0[aout]"
cmd += ["-filter_complex", ";".join(chains + [mix]), "-map", "0:v", "-map", "[aout]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-t", f"{length:.3f}", "-movflags", "+faststart", out]
subprocess.run(cmd, check=True)
print(out)
