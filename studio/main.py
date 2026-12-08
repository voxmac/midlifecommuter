# ===================== main.py: one episode, end to end =====================
# SPEC is injected above this file by tools/build_kernel.py. Locally: STUDIO_LOCAL=1 python tools/run_local.py episodes/EP01.json
import os, glob, json, shutil, time

def asset(name):
    """Files from the puddlepals-assets dataset (Kaggle) or ./assets (local)."""
    roots = [os.environ.get("STUDIO_ASSETS", ""), "/kaggle/input"]
    for r in roots:
        if not r: continue
        hits = [p for p in glob.glob(f"{r}/**/*", recursive=True) if os.path.basename(p).lower().startswith(name.lower())]
        if hits: return sorted(hits)[0]
    return None

def font_file(spec):
    """Caption/title font: an asset by name, else downloaded once (e.g. a Korean Google font for MIDLIFE COMMUTER)."""
    name = spec.get("font", "LuckiestGuy"); p = asset(name)
    if p: return p
    import urllib.request
    dst = f"/tmp/{name}.ttf"
    if not os.path.exists(dst): urllib.request.urlretrieve(spec["font_url"], dst)
    return dst

def previous_shot(ep, sid):
    hits = glob.glob(f"{os.environ.get('STUDIO_SHOTS', '/kaggle/input')}/**/{ep}_{sid}.mp4", recursive=True)
    return hits[0] if hits else None

def qc_on(spec):
    """The visual check needs about 17 GB next to the image models: on by default on the big GPUs (L40S, A100, H100)."""
    if not spec.get("qc", True) or os.environ.get("STUDIO_LOCAL"): return False
    try:
        import torch
        return torch.cuda.get_device_properties(0).total_memory > 40 * 2**30 or torch.cuda.device_count() > 1   # Kaggle 2x T4: checker on the 2nd GPU
    except Exception:
        return False

def produce(spec):
    ep = spec["id"]; t0 = time.time()
    landscape = spec.get("aspect", "16:9" if spec.get("format") == "bedtime" else "9:16") == "16:9"
    set_orientation(landscape)
    out_root = os.environ.get("STUDIO_OUT", "/kaggle/working/out")
    E = os.path.join(out_root, ep); os.makedirs(f"{E}/shots", exist_ok=True); os.makedirs(f"{E}/keys", exist_ok=True)
    report = {"episode": ep, "format": spec.get("format", "short"), "shots": {}}
    retake = set(spec.get("retake", []))
    shot_files, todo = {}, []
    for s in spec["shots"]:
        dst = f"{E}/shots/{s['id']}.mp4"
        if s.get("reuse"):
            shutil.copy(asset(s["reuse"]), dst); shot_files[s["id"]] = dst; report["shots"][s["id"]] = "reused " + s["reuse"]
        elif s.get("still_image"):      # a ready picture from assets as a still shot (no GPU)
            still_clip(asset(s["still_image"]), dst, s.get("dur", 5.0)); shot_files[s["id"]] = dst
            report["shots"][s["id"]] = "still " + s["still_image"]
        elif s.get("same_as"):          # music video: another cut of a shot made in this episode
            continue
        elif s["id"] not in retake and previous_shot(ep, s["id"]):
            shutil.copy(previous_shot(ep, s["id"]), dst); shot_files[s["id"]] = dst; report["shots"][s["id"]] = "kept from last run"
        else:
            todo.append(s); shot_files[s["id"]] = dst
    # narration first (CPU, a few minutes): a failure here must not cost the GPU work, so it only drops the voice
    lines = [{"key": s["id"], "text": s["say"], "speed": s.get("say_speed", spec.get("say_speed", 0.92))}
             for s in spec["shots"] if s.get("say") and not spec.get("song")]
    vo = {}
    if lines:
        try:
            log("narration:", len(lines), "lines"); vo = narrate(lines, f"{E}/edit/voice")
        except Exception as ex:
            log("NARRATION FAILED, continuing without voice:", ex); report["narration_error"] = str(ex)[:300]
    if todo:
        if not os.environ.get("STUDIO_LOCAL"):
            setup()
            ensure("image")
            if any(s.get("props") for s in todo):
                report["props"] = make_props(spec, todo, f"{E}/props")
            for s in todo:
                key = f"{E}/keys/{s['id']}.png"
                if s.get("key_image"):   # a keyframe already looked at and approved (keys-only preview run): used as is
                    shutil.copy(asset(s["key_image"]), key); report["shots"][s["id"]] = {"key_image": s["key_image"]}
                    cp = s.get("plate_image") and asset(s["plate_image"])   # an approved clean plate (looked at before animating)
                    if cp: shutil.copy(cp, key.replace(".png", "_clean.png")); log("clean plate", s["id"], "approved", s["plate_image"])
                    log("keyframe", s["id"], "approved", s["key_image"]); continue
                seed = make_keyframe(s, key, s.get("key_seed"))
                report["shots"][s["id"]] = {"key_seed": seed}
                log("keyframe", s["id"], seed)
                if spec.get("keys_only"):   # preview: a few more drawings of the same scene to choose from (~1 min each)
                    report["shots"][s["id"]]["variants"] = {}
                    for v in range(1, int(spec.get("key_variants", 3)) + 1):
                        vs = make_keyframe(s, key.replace(".png", f"_v{v}.png"), None)
                        report["shots"][s["id"]]["variants"][f"v{v}"] = vs
            if qc_on(spec):   # automatic check of every keyframe; a failing one is drawn again (new seed), up to twice
                stop_server(); report["qc"] = {}
                for s in [x for x in todo if not x.get("key_image")]:
                    key = f"{E}/keys/{s['id']}.png"; tries = []
                    for attempt in range(3):
                        r = qc_check([key], s["plate"], qc_who(s), must=s.get("must"), avoid=s.get("avoid_key")); tries.append(r["problems"])
                        if r["ok"] or attempt == 2: break
                        log("QC keyframe", s["id"], "redraw:", r["problems"])
                        ensure("image"); report["shots"][s["id"]]["key_seed"] = make_keyframe(s, key, None); stop_server()
                    report["qc"][s["id"]] = {"key_ok": r["ok"], "key_tries": len(tries), "key_problems": tries[-1]}
                    log("QC keyframe", s["id"], "ok" if r["ok"] else f"still failing: {r['problems']}")
                qc_unload(); ensure("image")
            if spec.get("keys_only"):   # preview run: keyframes only (minutes), looked at before any Wan GPU time is spent
                if spec.get("make_plates"):   # and the clean plates of the approved keyframes, to look at them too before the
                    for s in [x for x in todo if not x.get("still")]:   # paid animation (SH10: three plates showed a street
                        for kp in sorted(glob.glob(f"{E}/keys/{s['id']}.png") + glob.glob(f"{E}/keys/{s['id']}_v*.png")):   # indoors)
                            if kp.endswith("_clean.png"): continue
                            try: make_clean_plate(s, kp)   # every drawn variant too: keys and plates in one Kaggle round
                            except Exception as ex: log("clean plate", s["id"], kp, "failed:", ex)
                report["minutes_total"] = round((time.time() - t0) / 60, 1)
                json.dump(report, open(f"{E}/report.json", "w"), indent=1, ensure_ascii=False); log("DONE keys only"); return
            for s in [x for x in todo if not x.get("still") and not x.get("lipsync")]:
                try: make_clean_plate(s, f"{E}/keys/{s['id']}.png")   # background behind the characters, for bg_lock
                except Exception as ex: log("clean plate", s["id"], "failed:", ex)
            ensure("image")   # back to SDXL for anything drawn after this
            for s in [x for x in todo if x.get("still")]:
                still_clip(f"{E}/keys/{s['id']}.png", shot_files[s["id"]], s.get("dur", 5.0))
                report["shots"][s["id"]]["still"] = True
            moving = [x for x in todo if not x.get("still") and not x.get("lipsync")]
            sing = [x for x in todo if x.get("lipsync")]
            stop_server()
            # time budget (Kaggle stops a session at 12 h): lip-sync is reserved first, Wan shots that do not fit
            # become stills of their keyframe for now and are made on the next run ("kept from last run" keeps the rest)
            budget = spec.get("budget_min", 640) * 60
            if os.path.isdir("/kaggle/input"):   # Kaggle T4: ~20-30 min per Wan shot -> use the whole 12 h session
                budget = max(budget, 650 * 60)
            reserve = (len(sing) * 50 + (20 if sing else 0) + 25) * 60
            if moving:
                ensure("video")
                for s in moving:
                    if time.time() - t0 + reserve + (40 if os.path.isdir("/kaggle/input") else spec.get("wan_min", 40)) * 60 > budget:
                        os.makedirs(f"{E}/pending", exist_ok=True); shot_files[s["id"]] = f"{E}/pending/{s['id']}.mp4"
                        still_clip(f"{E}/keys/{s['id']}.png", shot_files[s["id"]], 5.0)   # not in shots/ → redone next run
                        report["shots"][s["id"]]["pending"] = True; report.setdefault("pending", []).append(s["id"])
                        log("over budget, pending:", s["id"]); continue
                    # Wan runs at cfg 1: its negative prompt is ignored and every word here pulls - "no scooter", "nobody else enters",
                    # "every scooter keeps its rider" put scooters and passers-by into SH07 shots. Only say what should be seen.
                    seed, sec = gen_shot(f"{E}/keys/{s['id']}.png", wan_prompt(s), shot_files[s["id"]], s.get("video_seed"), frames=s.get("frames", 81))
                    bg_lock(s, f"{E}/keys/{s['id']}.png", shot_files[s["id"]])
                    for _ in range(2):   # measured problem (characters left / walked up to the camera): make it again right away -
                        if not s.get("_lock_problem") or qc_on(spec): break   # does not need the visual checker (off on a T4: SH09 S9 kept 3 clones)
                        log("remake", s["id"], "-", s.pop("_lock_problem"))
                        seed, sec2 = gen_shot(f"{E}/keys/{s['id']}.png", wan_prompt(s), shot_files[s["id"]], None, frames=s.get("frames", 81))
                        bg_lock(s, f"{E}/keys/{s['id']}.png", shot_files[s["id"]]); sec += sec2
                    if s.get("_lock_problem") and not qc_on(spec):
                        report["shots"][s["id"]]["problem"] = s.pop("_lock_problem")
                    report["shots"][s["id"]].update({"video_seed": seed, "minutes": round(sec / 60, 1)})
                    log("shot", s["id"], f"{sec/60:.1f} min")
                    save = os.environ.get("STUDIO_SHOTS")   # keep each finished shot at once: a run cut off by a time limit
                    if save and os.access(save, os.W_OK):   # loses nothing (SH09: 4 h of Modal T4 lost at the 4 h timeout)
                        try:
                            shutil.copy(shot_files[s["id"]], f"{save}/{ep}_{s['id']}.mp4")
                            raw = shot_files[s["id"]][:-4] + "_raw.mp4"   # the unlocked take too: bg_lock can be redone on a CPU
                            if os.path.exists(raw): shutil.copy(raw, f"{save}/{ep}_{s['id']}_raw.mp4")   # (SH10: 3 shots had none)
                        except Exception as ex: log("save shot failed:", ex)
                stop_server()
                if qc_on(spec):   # check the animated shots too (first, middle, last frame); a failing one is made once more
                    for s in moving:
                        f = shot_files[s["id"]]
                        if not os.path.exists(f) or "/pending/" in f: continue
                        for attempt in range(2):
                            r = qc_check(qc_frames(f, f"{E}/keys/{s['id']}_qc"), s["plate"] + ". Motion: " + s["motion"], qc_who(s), avoid=s.get("avoid"))
                            if s.pop("_lock_problem", None):   # measured from the tracked masks: more reliable than the picture check
                                r = {"ok": False, "problems": r["problems"] + ["the characters leave the picture or walk up to the camera"]}
                            if r["ok"] or attempt == 1: break
                            log("QC shot", s["id"], "remake:", r["problems"]); qc_unload(); ensure("video")
                            # (this remake path still had the old words "no new people ... every scooter or bicycle keeps its rider" -
                            #  so every QC remake asked for scooters: SH07/SH08 retakes; now the same prompt as the first take)
                            seed, sec = gen_shot(f"{E}/keys/{s['id']}.png", wan_prompt(s), f, None, frames=s.get("frames", 81))
                            bg_lock(s, f"{E}/keys/{s['id']}.png", f)
                            report["shots"][s["id"]]["video_seed"] = seed; stop_server()
                        report.setdefault("qc", {}).setdefault(s["id"], {}).update({"shot_ok": r["ok"], "shot_problems": r["problems"]})
                        log("QC shot", s["id"], "ok" if r["ok"] else f"still failing: {r['problems']}")
                    qc_unload()
            if sing:
                shutil.rmtree(f"{CUI}/models", ignore_errors=True)   # disk for WanGP's weights
                song = spec["song"]; voc = f"{E}/edit/vocals.wav"; os.makedirs(f"{E}/edit", exist_ok=True)
                sh(f'"{ffmpeg_bin()}" -loglevel error -y -i "{asset(song["vocals"])}" "{voc}"')
                items = [{"id": x["id"], "image": f"{E}/keys/{x['id']}.png", "from": x["lipsync"]["from"], "to": x["lipsync"]["to"],
                          "prompt": x["lipsync"].get("prompt", "")} for x in sing]
                ls = lipsync_shots(items, spec["lipsync_preset"], voc, f"{E}/sing")
                for x in sing:
                    r = ls.get(x["id"], {}); f = f"{E}/sing/{x['id']}.mp4"
                    if r.get("ok") and os.path.exists(f): shutil.copy(f, shot_files[x["id"]])
                    else:
                        os.makedirs(f"{E}/pending", exist_ok=True); shot_files[x["id"]] = f"{E}/pending/{x['id']}.mp4"
                        still_clip(f"{E}/keys/{x['id']}.png", shot_files[x["id"]], 5.0); report.setdefault("pending", []).append(x["id"])
                    report["shots"][x["id"]].update({"lipsync": r.get("ok", False), "minutes": r.get("minutes"), "errors": r.get("errors")})
        else:
            raise RuntimeError("local run needs every shot as reuse or kept: " + ", ".join(s["id"] for s in todo))

    if spec.get("shots_only"):   # test runs (e.g. of the automatic check): stop before editing
        report["minutes_total"] = round((time.time() - t0) / 60, 1)
        json.dump(report, open(f"{E}/report.json", "w"), indent=1, ensure_ascii=False); log("DONE shots only"); return
    for s in spec["shots"]:
        if s.get("same_as"): shot_files[s["id"]] = shot_files[s["same_as"]]
    ff = ffmpeg_bin(); work = f"{E}/edit"; os.makedirs(work, exist_ok=True)
    tz = spec.get("teaser")
    if tz:   # cold open: a 1-1.5 s flash of the climax before the story starts ("how did this happen?")
        src = next(x for x in spec["shots"] if x["id"] == tz["shot"])
        a = tz.get("at", 2.0)
        spec = {**spec, "shots": [{"id": "TZ", "cut": [a, a + tz.get("dur", 1.3)], "camera": {"move": "push", "amount": 0.08},
                                   "sfx": [{"fx": "whoosh", "at": 0.0, "args": {"d": 0.4}, "vol": 0.6}] + tz.get("sfx", [])}]
                                 + spec["shots"]}
        shot_files["TZ"] = shot_files[tz["shot"]]
        if spec.get("music"): spec["music"] = [{**spec["music"][0], "from": "TZ"}] + spec["music"][1:]
    log("edit: assemble")
    tl, total, body = assemble(spec, shot_files, work, ff)
    voice_tl = []
    if vo:
        for s in spec["shots"]:
            if s["id"] in vo:
                v = vo[s["id"]]; st = tl[s["id"]]["start"] + s.get("say_at", 0.25)
                voice_tl.append({"start": st, "dur": v["dur"], "wav": v["wav"],
                                 "words": [[w, st + a, st + b] for w, a, b in v["words"]]})
        report["narration"] = {s: round(v["dur"], 2) for s, v in vo.items()}
        if any(v.get("placeholder") for v in vo.values()): report["narration_placeholder"] = True
    if spec.get("song"):     # music video: karaoke captions from the lyric timing (absolute song time)
        voice_tl = [{"start": ln[0][1], "dur": ln[-1][2] - ln[0][1], "wav": None, "words": ln} for ln in spec["lyrics_tl"]]
    log("edit: graphics")
    chap = f"{work}/chapter_video.mp4" if spec.get("series") else None
    motion = overlay(spec, tl, total, body, f"{work}/video.mp4", font_file(spec), ff, voice_tl, chap)
    log("edit: sound")
    soundtrack(spec, tl, total, motion, f"{work}/audio.wav", voice_tl)
    final = f"{E}/{ep}_{spec.get('slug', 'episode')}.mp4"
    finalize(f"{work}/video.mp4", f"{work}/audio.wav", final, ff)
    if spec.get("format") == "bedtime" and not landscape:   # old 9:16 bedtime specs: still deliver a regular 16:9 video
        vert = f"{work}/vertical.mp4"; os.replace(final, vert)
        fc = ("[0:v]split[a][b];[a]scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080,boxblur=24:2,"
              "eq=brightness=-0.10:saturation=1.1[bg];[b]scale=-2:1080[fg];[bg][fg]overlay=(W-w)/2:0,format=yuv420p[v]")
        sh(f'"{ff}" -y -loglevel error -i "{vert}" -filter_complex "{fc}" -map "[v]" -map 0:a -c:v libx264 -crf 18 '
           f'-preset veryfast -r 30 -c:a copy -movflags +faststart "{final}"')
        os.remove(vert)
    if chap:
        soundtrack(spec, tl, total, motion, f"{work}/chapter_audio.wav", voice_tl, chapter=True)
        finalize(chap, f"{work}/chapter_audio.wav", f"{E}/{ep}_chapter.mp4", ff)
    ser = spec.get("series", {})
    col = RAINBOW7[min(6, max(0, ser.get("chapter", 1) - 1))] if ser else None
    if spec.get("format", "short") == "bedtime" or landscape:     # regular video: landscape cover
        thumbnail(spec, tl, body, f"{E}/thumb.jpg", font_file(spec), ff, col, f"{E}/keys")
    else:                                             # Shorts: vertical cover + a wide one for the full episode
        thumbnail_vertical(spec, tl, body, f"{E}/thumb.jpg", font_file(spec), ff, col, f"{E}/keys")
        thumbnail(spec, tl, body, f"{E}/thumb_wide.jpg", font_file(spec), ff, col, f"{E}/keys")
    review_sheet(final, f"{E}/review.jpg", ff)
    shutil.rmtree(f"{work}/seg", ignore_errors=True)
    for f in (body, f"{work}/video.mp4", chap or ""):
        if f and os.path.exists(f): os.remove(f)
    report.update({"timeline": tl, "seconds": round(total, 2), "final": os.path.basename(final),
                   "upload": spec.get("upload", {}), "aspect": spec.get("aspect"), "minutes_total": round((time.time() - t0) / 60, 1)})
    json.dump(report, open(f"{E}/report.json", "w"), indent=1, ensure_ascii=False)
    log("DONE", final, f"{total:.1f}s", f"{report['minutes_total']} min")
    return final

def produce_cast(spec):
    """One-time job: expression / angle candidates for each character, for a person to pick from."""
    out = os.path.join(os.environ.get("STUDIO_OUT", "/kaggle/working/out"), spec["id"])
    setup()
    if spec.get("design") or spec.get("plates"):   # new characters / backgrounds from text
        ensure("image"); made = design_candidates(spec, out)
    elif spec.get("engine") == "qwen_edit":
        ensure("edit"); made = cast_candidates_edit(spec, out)
    else:
        ensure("image"); made = cast_candidates(spec, out)
    cast_sheets(made, out)
    for f in glob.glob(f"{out}/*_init.png"): os.remove(f)
    json.dump({"episode": spec["id"], "type": "design" if spec.get("design") or spec.get("plates") else "cast",
               "picks": list(spec.get("design", {})), "downloads": list(spec.get("plates", {})), "candidates": {k: len(v) for k, v in made.items()}},
              open(f"{out}/report.json", "w"), indent=1)
    stop_server(); log("DONE cast", sum(len(v) for v in made.values()), "candidates")

if __name__ == "__main__" and "SPEC" in globals():
    produce_cast(SPEC) if SPEC.get("type") == "cast" else produce(SPEC)
