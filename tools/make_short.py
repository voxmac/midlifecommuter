"""Builds a song Short spec (episodes/<id>.json) from a scene plan and the song's lyric timing.
usage: python tools/make_short.py shorts/SH01.json <timing.json from the song's prep release>
Plan: {"id", "song": "MC01", "pick": 1, "scenes": [{"lines": [0, 1] | "intro" | "outro", "end"?, "plate", "expr", "place"?, "camera"?}], ...}
Every scene is a still keyframe (plate + M cutout + light harmonising pass) with a slow camera move; captions are the
song's words, timed letter by letter from the Whisper alignment, coloured in karaoke style."""
import json, os, re, sys, difflib
PASS_KEYS = ("must", "avoid", "avoid_key", "props", "key_seed", "still", "key_image", "plate_image",
             "bg_lock", "lock_grow", "lock_reach", "move_zones", "freeze_zones", "track", "video_seed", "matte_v8")
SCENE_KEYS = set(PASS_KEYS) | {"_id", "_n", "lines", "end", "vend", "plate", "motion", "expr", "place", "camera", "cast", "char",
                               "flip", "extras", "dressed_for_work", "flashback"}

def _free_layouts(sc):
    """Layouts whose text area does not cover a face in this scene (from the cast placements)."""
    cast = sc.get("cast") or [{"place": sc.get("place", {"h": 0.5, "cx": 0.5, "foot": 0.95})}]
    tops = [c["place"].get("foot", 0.95) - c["place"]["h"] for c in cast]          # head tops (0 = top of frame)
    lefts = [c["place"]["cx"] - c["place"]["h"] * 0.4 for c in cast]
    ok = []
    if min(tops) > 0.30: ok += ["top", "band"]
    if min(tops) > 0.30 and min(tops) > 0.30: ok.append("split")
    if min(lefts) > 0.42: ok.append("side")
    if all(c["place"].get("foot", 0.95) - c["place"]["h"] * 0.8 < 0.55 for c in cast): ok.append("bottom_left")   # faces above the lower third
    return ok or ["top"]

def _thumb_scene(plan):
    """Thumbnail picture: the scene with the most people that includes the lead (the song's heart, not the closing shot)."""
    lead = plan.get("lead", "m"); best, bi = -1, len(plan["scenes"]) - 1
    for i, sc in enumerate(plan["scenes"]):
        who = [c["char"] for c in sc.get("cast", [])] or [sc["char"] if "char" in sc else lead]
        sc_ = len(who) + (10 if lead in who else 0) + (0.5 if sc.get("lines") not in ("intro", "outro") else 0)
        if sc_ > best: best, bi = sc_, i
    return bi

def _thumb_style(plan):
    """A different thumbnail layout / font / colour set for each Short, rotating with the Short number so neighbours on
    the channel grid never share a layout, font or colours (a rerun keeps the same one)."""
    n = int(re.sub(r"\D", "", plan["id"]) or 0) + 1
    lays = ["top", "bottom_left", "band", "split", "side"]; fonts = ["jua", "blackhan", "dohyeon", "gowun", "pen"]
    cols = ["warm", "night", "ink", "sunset", "mint"]
    sc = plan["scenes"][_thumb_scene(plan)]; free = _free_layouts(sc)
    lay = next(l for l in lays[n % 5:] + lays[:n % 5] if l in free)
    return {"layout": lay, "font": fonts[(n * 2) % 5], "colors": cols[(n * 3) % 5], "shot": f"S{plan['scenes'][_thumb_scene(plan)].get('_n', _thumb_scene(plan) + 1)}"}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plan = json.load(open(sys.argv[1], encoding="utf-8")); tm = json.load(open(sys.argv[2], encoding="utf-8"))
song = json.load(open(f"{ROOT}/songs/{plan['song']}.json", encoding="utf-8"))
norm = lambda x: re.sub(r"[\W_]", "", x.lower())
lines = [l.strip() for l in song["lyrics"].split("\n") if l.strip() and not l.strip().startswith("[")]
starts = [l["start"] for l in tm["lines"]]; ends = [l["end"] for l in tm["lines"]]
if len(lines) != len(starts) and all("line" in l for l in tm["lines"]):
    lines = [l["line"] for l in tm["lines"]]   # repeated chorus lines added to the timing (MC08) - captions follow what is sung
assert len(lines) == len(starts), (len(lines), len(starts))
heard = tm["heard"]
SKIP = plan.get("skip", round(starts[0] - 1.0, 2) if (starts[0] > 2.0 or starts[0] < 0.7) else 0.0)   # user: first sung line at 1 s
# (negative SKIP: the song starts singing at once, so it is delayed - first line still lands at 1 s; MC08)
COLD = None   # "cold_open": i -> the Short opens on lyric line i (the hook), then goes back to the first verse line
if plan.get("cold_open") is not None:
    h = plan["cold_open"]; hs, he = round(starts[h] - 0.25, 2), round(ends[h] + 0.2, 2); C = round(he - hs, 2)
    vs = round(max(0.0, starts[0] - 0.6), 2); SKIP = round(vs - C, 2); COLD = (h, hs, he, C, vs)
for i, sc in enumerate(plan["scenes"]): sc["_n"] = int(sc["_id"][1:]) if sc.get("_id") else i + 1   # shot ids stay S<original number> (cached shots match)
if SKIP:   # scenes that sat only in the trimmed intro are dropped; absolute "end" times move with the song
    keep = []
    for sc in plan["scenes"]:
        if sc.get("end"):
            if sc["end"] - SKIP < 1.5: print("note: intro scene dropped by the trim:", sc.get("plate", "")[:50]); continue
            sc = {**sc, "end": round(sc["end"] - SKIP, 2)}
        keep.append(sc)
    plan["scenes"] = keep
    starts0 = list(starts)
    starts = [x - SKIP for x in starts]; ends = [x - SKIP for x in ends]
    heard = [[h[0], h[1] - SKIP, h[2] - SKIP] + list(h[3:]) for h in heard]
units = [(ch, i, k) for i, l in enumerate(lines) for k, w in enumerate(l.split()) for ch in norm(w)]
sm = difflib.SequenceMatcher(None, [u[0] for u in units], [h[0] for h in heard], autojunk=False)
t = [None] * len(units)
for a, b, n in sm.get_matching_blocks():
    for j in range(n): t[a + j] = (heard[b + j][1], heard[b + j][2])
lyrics_tl = []
for i, l in enumerate(lines):
    words = l.split(); s0, s1 = starts[i], ends[i]; out = []
    for k, w in enumerate(words):
        got = [t[j] for j, u in enumerate(units) if u[1] == i and u[2] == k and t[j]]
        if got: a, b = got[0][0], got[-1][1]
        else: a = s0 + (s1 - s0) * k / len(words); b = s0 + (s1 - s0) * (k + 1) / len(words)
        if a <= 0.01: a = max(0.0, b - 0.3 * len(norm(w)) - 0.15)     # Whisper pins a song's first word to 0 s
        out.append([w, round(a, 2), round(max(b, a + 0.15), 2)])
    for j in range(1, len(out)):
        if out[j][1] < out[j - 1][1] + 0.05: out[j][1] = round(out[j - 1][1] + 0.12, 2); out[j][2] = max(out[j][2], out[j][1] + 0.15)
    lyrics_tl.append(out)
if COLD:   # the hook line's words at the very start (its own audio segment), before the story begins
    h, hs, he, C, vs = COLD
    lyrics_tl.insert(0, [[w, round(a + SKIP - hs, 2), round(b + SKIP - hs, 2)] for w, a, b, *_ in lyrics_tl[h]])
# ---- pre-flight lint: the mistakes found by hand in SH01, caught before any GPU time is spent ----
import re as _re
errors, notes = [], []
for n, sc in enumerate(plan["scenes"]):
    tag = f"scene {n + 1}"
    if plan.get("retake") and sc.get("_id", f"S{n + 1}") not in plan["retake"]: continue   # approved shots are kept as they are
    txt = " ".join([sc.get("plate", ""), sc.get("extras", ""), sc.get("motion", "")]).lower()
    if _re.search(r"scooter|motorbike|motorcycle|bicycle|\bbike\b", txt) and not _re.search(r"rid(es|ing|er)|on his|on her|sits on", txt):
        errors.append(f"{tag}: a scooter/bike is mentioned without its rider (it would move empty)")
    if _re.search(r"\b(appears?|walks in|pops? up|comes into view|enters)\b", sc.get("motion", "").lower()):
        errors.append(f"{tag}: the motion makes someone appear mid-shot; put them in the picture from the first frame")
    if plan.get("strict", True) and sc.get("motion") and not sc.get("must"):
        errors.append(f"{tag}: list in 'must' the objects the motion animates (they are checked in the keyframe before animating)")
    for w in ("steam", "smoke", "pot", "laptop", "phone", "swing", "slide", "door", "window", "clock", "tree", "leaves"):
        if _re.search(rf"\b{w}", sc.get("motion", "").lower()) and sc.get("must") and not any(w in m.lower() for m in sc["must"]) \
                and not (w == "steam" and any("pot" in m.lower() or "kettle" in m.lower() for m in sc["must"])) and w not in ("leaves",):
            errors.append(f"{tag}: the motion animates '{w}' but 'must' does not list it")
    # lessons SH03-SH06: things the picture and video models get wrong in the same way every time (docs/QC.md)
    plate, motion = sc.get("plate", "").lower(), sc.get("motion", "").lower()
    cast_beds = any(c.get("expr") == "bed" for c in (sc.get("cast") or [sc]))
    if cast_beds and _re.search(r"bedroom|\bbed\b(?!side)", _re.sub(r"no (bunk |loft |)bed|no furniture to sleep on", "", plate)):
        errors.append(f"{tag}: a bed comes with the cutout; a plate that says 'bedroom'/'bed' draws a second bed - describe only walls and small things")
    if cast_beds and "no bed" not in plate:
        errors.append(f"{tag}: a bed comes with the cutout; the plate must say 'no bed, no bunk bed, no mattress'")
    if _re.search(r"supermarket|convenience store|mart\b|grocery", plate) and "no glass" not in plate:
        errors.append(f"{tag}: shops get glass fridges that warp when the camera moves; say 'open shelves, no glass, no refrigerators'")
    if _re.search(r"\b(glass|mirror|aquarium|display case|refrigerator)\b", plate) and not _re.search(r"no (glass|mirror|refrigerator)", plate) and not sc.get("still"):
        errors.append(f"{tag}: glass/mirrors bend in animation; remove them or make the scene a still")
    if _re.search(r"\b(walks?|steps?|moves?|goes|comes) (over |up )?(to|toward|towards|into|around|across)\b", motion) and \
            len(sc.get("cast") or []) + len(sc.get("props") or []) > 1:
        errors.append(f"{tag}: someone walks toward another person/object - the video model walks through furniture; start them in the end position and animate only small moves (bend, turn, lean, reach)")
    if not sc.get("still") and _re.search(r"\b(bus|car|taxi|train|subway|truck)\b", motion) and \
            _re.search(r"\b(drives?|pulls? (away|out|off)|leaves?|departs?|moves? off)\b", motion) and \
            not (_re.search(r"to the (left|right)", motion) and "front first" in motion):
        errors.append(f"{tag}: a leaving vehicle needs its direction from the keyframe: 'drives forward to the left/right, front first' (look where its windscreen is) - SH08 S7 bus drove off backwards")
    if not sc.get("still") and _re.search(r"\b(runs?|running|walks?|walking|hurr(y|ies)|rush(es)?|dash(es)?)\b", motion) and \
            not _re.search(r"on the spot|in place|stays? in the (same place|middle)", motion):
        errors.append(f"{tag}: runners and walkers leave the picture within 3 s (SH08 S5); say 'runs on the spot ... stays in the same place in the picture' and let the edit's camera pan give the travel")
    if not sc.get("still") and _re.search(r"\b(walks?|walking|marches|marching|jogs?|jogging)\b[^,.]*\bon the spot\b", motion) and not sc.get("walk_ok"):
        errors.append(f"{tag}: a front-facing walker 'on the spot' still walks at the camera and grows to a giant close-up (SH11 S12); give a standing gesture instead (wipes forehead, sighs, shrugs, lifts the bags a little)")
    if _re.search(r"\bpuff(s|ing)? (out |up )?(his |her |their )?cheeks\b", motion):
        errors.append(f"{tag}: 'puffs out his cheeks' makes the character's face round and fat for the whole shot (SH11 S12) - use 'lets out a long breath' or 'blows out a tired sigh'")
    if not sc.get("still") and _re.search(r"\b(quickly|fast|rapidly|furiously|wildly|frantically)\b", motion) and \
            _re.search(r"\b(duster|broom|mop|brush|racket|bat|flag|towel|fan|stick|cloth)\b", motion):
        errors.append(f"{tag}: a fast-swung prop smears into a motion-blur ghost (SH11 S11 feather duster); swing it slowly or hold it still")
    if _re.search(r"\b(sign|poster|screen|tv|television|monitor)\b", plate) and not _re.search(r"no (signs|text|letters)", plate):
        notes.append(f"{tag}: signs and screens get fake letters or moving pictures - consider 'no signs with letters'")
    if not _re.search(r"korea|seoul|busan|daegu", sc.get("plate", "").lower()):
        sc["plate"] = sc["plate"] + ", in present-day South Korea"; notes.append(f"{tag}: added 'present-day South Korea' to the place")
    for c in sc.get("cast", []) or [{"char": sc["char"] if "char" in sc else plan.get("lead", "m"), "expr": sc.get("expr"), "place": sc.get("place", {})}]:
        if plan.get("lead") == "mh" and c["char"] == "m" and not sc.get("flashback"):
            errors.append(f"{tag}: this song is after M left the company; use 'mh' (everyday clothes), not 'm' (suit, badge, briefcase)")
        if c["char"] == "m" and not sc.get("dressed_for_work") and _re.search(r"bedroom|kitchen|living room|bathroom|at home|apartment entrance|hyeongwan", sc.get("plate", "").lower()):
            errors.append(f"{tag}: M in his office suit inside the home; use 'mh' (everyday clothes)")
        if c.get("expr") == "seated":
            errors.append(f"{tag}: the 'seated' pose carries its own bench; use a standing pose or a seat drawn in the place")
        pl = {"h": 0.5, "cx": 0.5, "foot": 0.95, **c.get("place", {})}
        half = pl["h"] * 1920 * (1.5 if c.get("expr") == "bed" else 0.4) / 1080 / 2   # cutouts: a person is about 0.38 of their height wide; the bed about 1.46
        if pl["cx"] - half < 0.02 or pl["cx"] + half > 0.98:
            errors.append(f"{tag}: {c['char']} would be cut off at the frame edge (cx {pl['cx']}, h {pl['h']})")
        if pl["foot"] - pl["h"] < 0.08:
            errors.append(f"{tag}: {c['char']}'s head would hit the top of the frame")
up = plan.get("upload", {})   # every Short ships with its own title, description and tags
if not up.get("title") or len(up["title"]) > 100: errors.append("upload: a title of at most 100 characters is needed")
if "#shorts" not in up.get("title", "").lower() + up.get("description", "").lower(): errors.append("upload: add #shorts to the title or description")
if len(up.get("description", "")) < 80: errors.append("upload: write a description (lyrics hook, story line, comment question, AI note, hashtags)")
if not up.get("tags"): errors.append("upload: add tags")
for x in notes: print("note:", x)
if errors:
    print("\n".join("LINT: " + e for e in errors)); sys.exit("scene plan has problems; fix them before spending GPU time")
total = round(plan["seconds"] - SKIP, 2)
total = min(total, round(ends[-1] + plan.get("outro_sec", 4.5), 2))   # last line + ~2 s of ringing out + 2.5 s fade   # no long instrumental tail either
shots = []
for n, sc in enumerate(plan["scenes"]):
    ls = sc["lines"]
    a = 0.0 if n == 0 else shots[-1]["slot"][1]
    nxt = plan["scenes"][n + 1]["lines"] if n + 1 < len(plan["scenes"]) else None
    if ls == "cold": b = sc.get("vend", COLD[3])   # several cold-open shots: "vend" = video time where this one ends
    elif sc.get("end"): b = sc["end"]   # split a long instrumental intro into several scenes ("lines": "intro", "end": s)
    else: b = total if nxt is None else (ends[-1] + 0.3 if nxt == "outro" else starts[nxt[0]] - 0.15)
    place = {"h": 0.5, "cx": 0.5, "foot": 0.95, "shadow": 0.45, **sc.get("place", {})}
    shot = {"id": f"S{sc.get('_n', n + 1)}", "slot": [round(a, 2), round(b, 2)], "plate": sc["plate"],
            "camera": sc.get("camera", {"move": "push", "amount": 0.04})}
    if sc.get("motion"):   # animated with Wan 2.2 (16 fps): enough frames to cover the slot, 4k+1
        fr = min(121, 4 * int(((b - a) * 16 + 3) // 4) + 5)
        shot.update({"motion": sc["motion"], "frames": fr})
    else:
        shot.update({"still": True, "dur": round(b - a + 0.6, 2)})
    if sc.get("cast"):   # several people: M's family, colleagues, friends ...
        shot["cast"] = [{"char": c["char"], "expr": c.get("expr"), "flip": c.get("flip", False),
                         "place": {"h": 0.5, "cx": 0.5, "foot": 0.93, "shadow": 0.45, **c.get("place", {})}} for c in sc["cast"]]
    else:
        shot.update({"char": sc["char"] if "char" in sc else plan.get("lead", "m"), "expr": sc.get("expr"), "place": place})
    if sc.get("extras"): shot["extras"] = sc["extras"]   # passers-by, commuters, elderly people in the background
    for k in PASS_KEYS:   # scene-specific checks and per-shot render settings, copied as they are
        if k in sc: shot[k] = sc[k]
    shots.append(shot)
unknown = sorted({k for sc in plan["scenes"] for k in sc} - SCENE_KEYS)
if unknown:   # SH08: lock_grow/freeze_zones were written in the plan but never reached the renderer - a silently ignored fix
    sys.exit(f"unknown scene keys {unknown}: add them to PASS_KEYS (passed to the renderer) or SCENE_KEYS")
spec = {"id": plan["id"], "slug": plan["slug"], "format": "mv", "aspect": "9:16", "lead": plan.get("lead", "m"),
        "song": {"file": f"{plan['song']}_v{plan['pick']}", "at": max(0.0, -SKIP), "skip": max(0.0, SKIP), "sfx_vol": 0.0,
                 **({"segments": [[COLD[1], COLD[2]], [COLD[4], None]]} if COLD else {})},
        "lyrics_tl": lyrics_tl, "font": "Jua-Regular",
        "font_url": "https://github.com/google/fonts/raw/main/ofl/jua/Jua-Regular.ttf",
        "thumb": {**_thumb_style(plan), **plan.get("thumb", {})},
        "brand": "MIDLIFE COMMUTER", "cap_y": plan.get("cap_y", 0.83), "cap_size": plan.get("cap_size", 60), "cap_line": True, "top_label": plan.get("top_label"),
        "title_card": None if plan.get("title_card") is False else {**{k: v for k, v in _thumb_style(plan).items() if k in ("font", "colors")},
                       "text": plan.get("thumb", {}).get("text", []), "until": round(min(ends[0] + 0.4, 4.5), 2), **(plan.get("title_card") or {})},
        "qc": plan.get("qc", True), "budget_min": plan.get("budget_min", 220), "wan_min": plan.get("wan_min", 8), "hook": plan.get("hook", []),
        "end_tag": "", "loop_drop": False, "chirps": False, "tracker": False, "captions": True,
        "props": plan.get("props", {}), "retake": plan.get("retake", []), "keys_only": plan.get("keys_only", False), "make_plates": plan.get("make_plates", False), "key_variants": plan.get("key_variants", 3), "upload": plan["upload"], "gpu": plan.get("gpu", "T4"), "kaggle_accel": plan.get("kaggle_accel", "NvidiaTeslaT4"), "kaggle_suffix": plan.get("kaggle_suffix", ""), "lightning_gpu": plan.get("lightning_gpu", "L40S"), "lightning_interruptible": plan.get("lightning_interruptible", True), "shots": shots}
dst = f"{ROOT}/episodes/{plan['id']}.json"
json.dump(spec, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(dst, len(shots), "scenes,", sum(len(x) for x in lyrics_tl), "caption words")
