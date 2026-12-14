# ===================== relock.py: redo bg_lock on saved raw shots, on a CPU (no GPU credit) =====================
# python tools/relock.py SH09 S3 S6 ...   (shots/clean plates are fetched from the Modal volume by the workflow)
# Writes relock/<id>_<shot>.jpg: per sampled time  raw Wan | old locked | new locked, plus relock/<id>_<shot>.mp4.
import os, sys, json, shutil, subprocess, hashlib
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, "studio")
g = {"__name__": "gen", "json": json}   # the kernel is the studio modules pasted together (tools/build_kernel.py)
for m in ("sfx.py", "voice.py", "gen.py", "edit.py", "qc.py"): exec(compile(open(f"studio/{m}").read(), f"studio/{m}", "exec"), g)

ep_id, want = sys.argv[1], sys.argv[2:]
ep = json.load(open(f"episodes/{ep_id}.json"))
g["set_orientation"](ep.get("aspect") == "16:9")
os.makedirs("relock", exist_ok=True); os.makedirs("/tmp/rl", exist_ok=True)

def frames_of(p, ts):
    out = []
    for t in ts:
        r = subprocess.run([g["ffmpeg_bin"](), "-v", "error", "-ss", f"{t:.2f}", "-i", p, "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True)
        out.append(Image.open(__import__("io").BytesIO(r.stdout)).convert("RGB") if r.stdout else Image.new("RGB", (480, 832)))
    return out

for s in ep["shots"]:
    if want and s["id"] not in want: continue
    if not g["lock_applies"](s): print(s["id"], "no bg_lock"); continue
    raw = f"vol/{ep_id}_{s['id']}_raw.mp4"; old = f"vol/{ep_id}_{s['id']}.mp4"
    if not os.path.exists(raw): print(s["id"], "no raw shot on the volume"); continue
    key = f"/tmp/rl/{ep_id}_{s['id']}.png"   # per episode: a stale SH09 S9 plate was once laid under SH10 S9
    if os.path.exists(key.replace(".png", "_clean.png")): os.remove(key.replace(".png", "_clean.png"))
    shutil.copy(f"assets/{s['key_image']}", key)
    if s.get("plate_image"):   # an approved plate travels with the keyframe
        shutil.copy(f"assets/{s['plate_image']}", key.replace(".png", "_clean.png"))
    else:
        base = open(key, "rb").read() + json.dumps(g["shot_members"](s), sort_keys=True).encode()
        for tag in (hashlib.md5(base + b"v3").hexdigest()[:16], hashlib.md5(base + b"v2").hexdigest()[:16], hashlib.md5(base).hexdigest()[:16]):   # v3 plates, then older ones
            if os.path.exists(f"vol/plates/{tag}.png"): shutil.copy(f"vol/plates/{tag}.png", key.replace(".png", "_clean.png")); break
        else: print(s["id"], "no cached clean plate"); continue   # never let bg_lock invent one here
    new = f"/tmp/rl/{s['id']}.mp4"; shutil.copy(raw, new)
    g["bg_lock"](s, key, new)
    os.replace(new, f"relock/{ep_id}_{s['id']}.mp4")
    n = float(s.get("frames", 69)) / 16; ts = [n * k / 5 for k in range(1, 5)]
    rows = [frames_of(p, ts) for p in (raw, old, f"relock/{ep_id}_{s['id']}.mp4")]
    tw, th = 360, 630
    sheet = Image.new("RGB", (tw * 3, th * len(ts) + 30), "white"); d = ImageDraw.Draw(sheet)
    for c, name in enumerate(("raw Wan", "old lock", "new lock")): d.text((c * tw + 8, 8), name, fill="black")
    for r_, t in enumerate(ts):
        for c in range(3): sheet.paste(rows[c][r_].resize((tw, th)), (c * tw, 30 + r_ * th))
    sheet.save(f"relock/{ep_id}_{s['id']}.jpg", quality=88)
    print(s["id"], "done", s.get("_lock_problem", ""))
