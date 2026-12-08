import json, subprocess, sys
from pathlib import Path
import imageio_ffmpeg
frames, out = Path(sys.argv[1]), Path(sys.argv[2])
ts = json.loads((frames / "timestamps.json").read_text())   # n images + l'heure de fin
n = len(ts) - 1
lines = [f"file '{(frames / f'{i:05d}.jpg').as_posix()}'\nduration {max(ts[i + 1] - ts[i], 0.001):.4f}" for i in range(n)]
lines.append(f"file '{(frames / f'{n - 1:05d}.jpg').as_posix()}'")
lst = frames / "list.txt"; lst.write_text("\n".join(lines))
ff = imageio_ffmpeg.get_ffmpeg_exe()
subprocess.run([ff, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                "-vf", "fps=30,format=yuv420p", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
                "-movflags", "+faststart", str(out)], check=True)
for t in sys.argv[3:]:
    subprocess.run([ff, "-y", "-loglevel", "error", "-ss", t, "-i", str(out), "-frames:v", "1", "-vf", "scale=960:-1",
                    str(out.parent / f"check_{t}.jpg")], check=True)
print(out, round(out.stat().st_size / 1e6, 1), "MB,", round(ts[-1] - ts[0], 1), "s")
