# Génère la voix off française (une piste par réplique) + leurs durées.
#   vidvenv\Scripts\python tts.py <dossier audio>      (nécessite edge-tts et imageio-ffmpeg, accès Internet)
import asyncio
import json
import re
import subprocess
import sys
from pathlib import Path

import edge_tts
import imageio_ffmpeg

VOICE = "fr-FR-HenriNeural"
OUT = Path(sys.argv[1])
LINES = json.loads((Path(__file__).parent / "narration.json").read_text(encoding="utf-8"))


def duration(path):
    err = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-i", str(path)], capture_output=True, text=True).stderr
    h, m, s = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err).groups()
    return int(h) * 3600 + int(m) * 60 + float(s)


async def main():
    OUT.mkdir(parents=True, exist_ok=True)
    durs = {}
    for key, text in LINES.items():
        mp3 = OUT / f"{key}.mp3"
        await edge_tts.Communicate(text, VOICE, rate="+0%").save(str(mp3))
        durs[key] = round(duration(mp3), 2)
        print(f"{key:9s} {durs[key]:5.1f} s")
    (OUT / "durations.json").write_text(json.dumps(durs, indent=1))
    print("total", round(sum(durs.values()), 1), "s")


asyncio.run(main())
