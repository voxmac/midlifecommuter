# ===================== gen.py: Kaggle GPU setup, ComfyUI API, keyframe compositing, Wan shots =====================
import os, re, sys, json, time, glob, shutil, subprocess, urllib.request, urllib.error, random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

WORK = "/kaggle/working"
OUT = f"{WORK}/out"
CUI = "/tmp/ComfyUI"

def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)

def sh(cmd, check=True):
    r = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    if check and r.returncode != 0:
        print(r.stdout[-3000:]); print(r.stderr[-3000:]); raise RuntimeError(f"failed: {cmd}")
    return r.stdout

def find_input(word):
    # exact name first: a substring match made "m_cut" find "jmom_cut.png" (CAST15 drew M's edits on his mother)
    files = glob.glob("/kaggle/input/**/*", recursive=True); w = word.lower()
    exact = [p for p in files if os.path.splitext(os.path.basename(p))[0].lower() == w]
    hits = exact or [p for p in files if os.path.basename(p).lower().startswith(w)] or [p for p in files if w in os.path.basename(p).lower()]
    return sorted(hits)[0] if hits else None

def setup():
    import torch, torchvision
    assert torch.cuda.is_available(), "no GPU: set accelerator NvidiaTeslaT4"
    os.makedirs(OUT, exist_ok=True)
    log("torch", torch.__version__)
    if not os.path.exists(f"{CUI}/main.py"):
        sh(f"git clone --depth 1 https://github.com/comfyanonymous/ComfyUI {CUI}")
    for repo in ["city96/ComfyUI-GGUF", "cubiq/ComfyUI_IPAdapter_plus"]:
        d = f"{CUI}/custom_nodes/{repo.split('/')[1]}"
        if not os.path.exists(d): sh(f"git clone --depth 1 https://github.com/{repo} {d}")
    if os.environ.get("STUDIO_DEPS_READY"):   # Modal: ComfyUI and its requirements are baked into the image
        return
    open("/tmp/constraints.txt", "w").write(f"torch=={torch.__version__}\ntorchvision=={torchvision.__version__}\n")
    TORCH_LINE = re.compile(r"^\s*(torch|torchvision|torchaudio)\s*([<>=!~;].*)?$", re.I)
    for req in [f"{CUI}/requirements.txt"] + glob.glob(f"{CUI}/custom_nodes/*/requirements.txt"):
        lines = [l for l in open(req).read().splitlines() if l.strip() and not TORCH_LINE.match(l)]
        open("/tmp/req.txt", "w").write("\n".join(lines))
        sh(f"{sys.executable} -m pip install -q -c /tmp/constraints.txt -r /tmp/req.txt")
    sh(f"{sys.executable} -m pip install -q -c /tmp/constraints.txt gguf imageio-ffmpeg huggingface_hub")

QUANT = "Q4_K_M"
MODELS = {
    "image": [
        ("stabilityai/stable-diffusion-xl-base-1.0", "sd_xl_base_1.0.safetensors", "checkpoints", None),
        ("h94/IP-Adapter", "sdxl_models/ip-adapter-plus_sdxl_vit-h.safetensors", "ipadapter", None),
        ("h94/IP-Adapter", "models/image_encoder/model.safetensors", "clip_vision", "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"),
    ],
    "video": [
        ("QuantStack/Wan2.2-I2V-A14B-GGUF", f"HighNoise/Wan2.2-I2V-A14B-HighNoise-{QUANT}.gguf", "unet", None),
        ("QuantStack/Wan2.2-I2V-A14B-GGUF", f"LowNoise/Wan2.2-I2V-A14B-LowNoise-{QUANT}.gguf", "unet", None),
        ("lightx2v/Wan2.2-Distill-Loras", r"re:wan2\.2_i2v_A14b_high_noise_lora_rank64_lightx2v_4step.*\.safetensors", "loras", "wan22_i2v_lightning_high.safetensors"),
        ("lightx2v/Wan2.2-Distill-Loras", r"re:wan2\.2_i2v_A14b_low_noise_lora_rank64_lightx2v_4step.*\.safetensors", "loras", "wan22_i2v_lightning_low.safetensors"),
        ("Comfy-Org/Wan_2.1_ComfyUI_repackaged", "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", "text_encoders", None),
        ("Comfy-Org/Wan_2.1_ComfyUI_repackaged", "split_files/vae/wan_2.1_vae.safetensors", "vae", None),
    ],
    # Qwen-Image-Edit 2509 (Apache-2.0): instruction edits that keep the character ("make him cry, keep the rest")
    "edit": [
        ("QuantStack/Qwen-Image-Edit-2509-GGUF", r"re:(?i)edit-2509.*Q4_K_M\.gguf$", "unet", "qwen_edit_2509.gguf"),
        ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", "text_encoders", None),
        ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/vae/qwen_image_vae.safetensors", "vae", None),
        ("lightx2v/Qwen-Image-Lightning", r"re:(?i)edit-2509.*lightning.*4steps.*\.safetensors$", "loras", "qwen_edit_lightning.safetensors"),
    ],
}

def fetch(repo, name, sub, rename):
    from huggingface_hub import hf_hub_download, list_repo_files
    if name.startswith("re:"):
        pat = re.compile(name[3:]); hits = sorted(f for f in list_repo_files(repo) if pat.search(f.split("/")[-1]))
        if not hits: raise RuntimeError(f"{repo}: no file matches {name}")
        name = hits[-1]
    dest_dir = f"{CUI}/models/{sub}"; os.makedirs(dest_dir, exist_ok=True)
    dest = f"{dest_dir}/{rename or name.split('/')[-1]}"
    if os.path.exists(dest): return False
    log("download", repo, name)
    shutil.move(hf_hub_download(repo, name, local_dir="/tmp/hf_dl"), dest); return True

PORT = 8188; URL = f"http://127.0.0.1:{PORT}"; SERVER = None
def server_alive():
    try: urllib.request.urlopen(URL + "/system_stats", timeout=3); return True
    except Exception: return False
def start_server():
    global SERVER
    stop_server()
    lg = open(f"{OUT}/comfyui.log", "a")
    SERVER = subprocess.Popen([sys.executable, "main.py", "--listen", "127.0.0.1", "--port", str(PORT), "--fp32-vae",
                               "--disable-auto-launch"], cwd=CUI, stdout=lg, stderr=subprocess.STDOUT,
                              env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"})
    for _ in range(300):
        if server_alive(): log("ComfyUI ready"); return
        if SERVER.poll() is not None: break
        time.sleep(1)
    print(open(f"{OUT}/comfyui.log").read()[-4000:]); raise RuntimeError("ComfyUI did not start")
def stop_server():
    global SERVER
    if SERVER and SERVER.poll() is None:
        SERVER.terminate()
        try: SERVER.wait(30)
        except subprocess.TimeoutExpired: SERVER.kill(); SERVER.wait()
    SERVER = None
def ensure(kind):
    new = False
    for m in MODELS[kind]: new = fetch(*m) or new
    if new or not server_alive(): start_server()

def _get(path): return json.load(urllib.request.urlopen(URL + path, timeout=60))
def _post(path, data):
    req = urllib.request.Request(URL + path, data=json.dumps(data).encode(), headers={"Content-Type": "application/json"})
    try: return json.load(urllib.request.urlopen(req, timeout=60))
    except urllib.error.HTTPError as e: raise RuntimeError("ComfyUI rejected graph:\n" + e.read().decode()[:3000])
_INFO = {}
def fill_defaults(graph):
    """ComfyUI nodes gain required inputs between versions; fill any we didn't set with the node's own default."""
    for node in graph.values():
        cls = node["class_type"]
        if cls not in _INFO:
            try: _INFO[cls] = _get(f"/object_info/{cls}").get(cls, {})
            except Exception: _INFO[cls] = {}
        for k, spec in _INFO[cls].get("input", {}).get("required", {}).items():
            if k in node["inputs"] or not isinstance(spec, (list, tuple)) or not spec: continue
            opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
            if "default" in opts: node["inputs"][k] = opts["default"]
            elif isinstance(spec[0], list) and spec[0]: node["inputs"][k] = spec[0][0]
            elif spec[0] == "COMBO" and opts.get("options"): node["inputs"][k] = opts["options"][0]
            else: continue
            log(f"  {cls}.{k} not set -> default {node['inputs'][k]!r}")

def run(graph, timeout=5400):
    fill_defaults(graph)
    pid = _post("/prompt", {"prompt": graph, "client_id": "studio"})["prompt_id"]; t0 = time.time()
    while time.time() - t0 < timeout:
        if SERVER is not None and SERVER.poll() is not None:
            print(open(f"{OUT}/comfyui.log").read()[-3000:]); raise RuntimeError("ComfyUI died (out of memory?)")
        h = _get(f"/history/{pid}")
        if pid in h:
            st = h[pid].get("status", {})
            if st.get("status_str") == "error": raise RuntimeError("generation error: " + json.dumps(st.get("messages", [])[-2:])[:2000])
            files = [os.path.join(CUI, "output", im.get("subfolder", ""), im["filename"])
                     for o in h[pid]["outputs"].values() for im in o.get("images", [])]
            return files, time.time() - t0
        time.sleep(2)
    raise RuntimeError("timeout")
def to_input(path):
    os.makedirs(f"{CUI}/input", exist_ok=True)
    name = f"{int(time.time()*1000)}_{os.path.splitext(os.path.basename(path))[0]}.png"
    im = Image.open(path)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA"); bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); im = Image.alpha_composite(bg, im)
    im.convert("RGB").save(f"{CUI}/input/{name}"); return name

STYLE_3D = ("3d render, pixar style animated movie character, soft subsurface scattering, detailed soft texture, "
            "big glossy expressive eyes, cinematic soft key light with warm rim light, shallow depth of field, high detail, 8k")
NEG_3D = ("2d, flat, illustration, lineart, outline, sketch, anime, photo of a real animal, realistic animal, creepy, uncanny, "
          "scary, extra limbs, deformed, blurry, lowres, text, watermark, logo, black outline, thick lines, cel shading, flat colors")
PANELS_NEG = "collage, split screen, multiple panels, triptych, comic panels, grid of images, frame border, pagoda, temple, japanese architecture, chinese architecture"
PLATE_NEG = "animal, duck, bird, frog, turtle, cloud creature, character, creature, person, people, text, watermark, 2d, flat, illustration, lowres, blurry, " + PANELS_NEG
PLATE_STYLE = "cinematic 3d animated movie background, pixar style environment, no characters, shallow depth of field"
BIBLE = {
    "pip": "cute baby duckling, round head and egg-shaped body, fluffy cream ivory down feathers, little feather tuft on top of the head, orange beak and webbed feet, big glossy black eyes",
    "momo": "chubby baby frog, wide low dumpling-shaped body, soft glossy pastel pink skin, cream belly, two huge round glossy black eyes on top of the head",
    "tock": "baby turtle standing on short legs, big round head with very large glossy brown eyes, light green skin, domed green shell with hexagon pattern, pale yellow belly plates",
    "bibi": "baby cloud creature, fluffy cotton candy cloud body with soft round bumps, pale pink, small shiny black eyes, rosy cheeks, tiny smile, floating",
    # MIDLIFE COMMUTER (second channel): M, the commuting dad
    "m": "middle-aged Korean office worker man in his late 40s, short black hair graying at the temples, round thin-framed glasses, "
         "kind tired eyes, slight smile lines, grey wool coat over a white shirt and navy tie, employee ID badge on a lanyard, "
         "dark trousers, brown shoes, holding a worn brown leather briefcase",
    "mh": "the same middle-aged Korean man after leaving his company, short black hair graying at the temples, round thin-framed glasses, "
          "heather-grey knit cardigan over a white t-shirt, loose navy trousers, grey slip-on shoes, empty hands",
    "wm": "the mother, a Korean woman about 40 with long wavy brown hair, light beige blazer over a white blouse, black slacks, a black shoulder bag, a company ID badge",
    "jun": "a Korean young man about 26, a job seeker, slim, messy short black hair, light grey hoodie over a white t-shirt, dark jeans, white sneakers",
    "jmom": "his mother, a Korean woman in her late 50s, short permed black hair with some grey, floral blouse under a padded purple vest",
    # M's people: family, office, friend (same 3D animated look)
    "wife": "Korean woman in her mid 40s, M's wife, warm kind face, shoulder-length wavy dark brown hair, beige cardigan over a white blouse, blue jeans",
    "son": "Korean boy about 12 years old, M's son, short black hair, navy hoodie, jeans, sneakers, school backpack",
    "daughter": "Korean girl about 8 years old, M's daughter, black hair in two pigtails with yellow ribbons, pink dress, white sneakers",
    "junior": "young Korean office worker in his early 30s, M's junior colleague, neat short hair, white shirt with rolled sleeves, ID badge lanyard, laptop under his arm",
    "boss": "Korean manager in his late 50s, M's boss, balding with grey hair at the sides, thick eyebrows, dark navy suit and red tie, stern but comic",
    "friend": "Korean man in his late 40s, M's old school friend, chubby and cheerful, short hair, padded olive jacket over a hoodie, baseball cap",
    "grandma": "Korean grandmother in her mid 70s, M's mother, short permed grey hair, gentle wrinkled smiling face, floral blouse and a purple padded vest",
    "grandpa": "Korean grandfather in his late 70s, M's father, thin white hair, kind wrinkled face, beige jacket over a sweater, walking cane",
    # SH16 (MC16 delivery rider) - varied cast, 2027-01-01
    "rider": "Korean young man about 24, food delivery rider, yellow open-face helmet, yellow jacket over a blue top, dark grey pants, blue sneakers",
    "nurse": "Korean woman about 30, hospital night-shift nurse, light blue scrubs and cap, white shoes",
    "student": "Korean high school boy about 17, round glasses, grey school blazer with a striped tie, grey trousers",
    "builder": "Korean construction worker in his mid 50s, white safety helmet, grey moustache, orange high-visibility vest over an orange shirt, jeans, brown boots",
    # SH17 (MC17 market mother ballad)
    "vmom": "Korean woman about 62, traditional market vegetable seller, grey hair in a headscarf band, grey quilted jacket, dark apron, baggy trousers",
    "son35": "Korean man about 35, office worker, neat black hair, navy coat over a grey sweater, dark trousers, brown shoes",
    "kidson": "Korean boy about 9, bowl-cut black hair, red puffer jacket, blue jeans, red sneakers, blue backpack",
    "fishman": "Korean man about 55, traditional market fish seller, bald, round glasses, yellow apron over a blue shirt, rubber boots",
}

def gen_image(prompt, neg=NEG_3D, w=None, h=None, seed=None, init=None, denoise=1.0, steps=30, cfg=6.0, prefix="img",
              ref=None, ref_weight=0.6, mask=None):
    """SDXL txt2img / img2img. ref = an image the result should resemble (IP-Adapter, prompt keeps priority)."""
    seed = random.randint(0, 2**31 - 1) if seed is None else seed
    w, h = w or W, h or H
    g = {"ckpt": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sd_xl_base_1.0.safetensors"}},
         "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["ckpt", 1]}},
         "neg": {"class_type": "CLIPTextEncode", "inputs": {"text": neg, "clip": ["ckpt", 1]}}}
    model = ["ckpt", 0]
    if ref:
        g["refimg"] = {"class_type": "LoadImage", "inputs": {"image": to_input(ref)}}
        g["ipl"] = {"class_type": "IPAdapterUnifiedLoader", "inputs": {"model": ["ckpt", 0], "preset": "PLUS (high strength)"}}
        g["ipa"] = {"class_type": "IPAdapter", "inputs": {"model": ["ipl", 0], "ipadapter": ["ipl", 1], "image": ["refimg", 0],
                    "weight": ref_weight, "start_at": 0.0, "end_at": 1.0, "weight_type": "prompt is more important"}}
        model = ["ipa", 0]
    if init:
        g["init"] = {"class_type": "LoadImage", "inputs": {"image": to_input(init)}}
        g["scale"] = {"class_type": "ImageScale", "inputs": {"image": ["init", 0], "upscale_method": "lanczos", "width": w, "height": h, "crop": "center"}}
        g["enc"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["scale", 0], "vae": ["ckpt", 2]}}; latent = ["enc", 0]
        if mask:   # repaint only the white part of the mask (e.g. the face), keep the rest
            g["mimg"] = {"class_type": "LoadImage", "inputs": {"image": to_input(mask)}}
            g["mscale"] = {"class_type": "ImageScale", "inputs": {"image": ["mimg", 0], "upscale_method": "bilinear", "width": w, "height": h, "crop": "center"}}
            g["mask"] = {"class_type": "ImageToMask", "inputs": {"image": ["mscale", 0], "channel": "red"}}
            g["nm"] = {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["enc", 0], "mask": ["mask", 0]}}; latent = ["nm", 0]
    else:
        g["empty"] = {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}}; latent = ["empty", 0]
    g["ks"] = {"class_type": "KSampler", "inputs": {"model": model, "seed": seed, "steps": steps, "cfg": cfg,
               "sampler_name": "dpmpp_2m", "scheduler": "karras", "positive": ["pos", 0], "negative": ["neg", 0],
               "latent_image": latent, "denoise": denoise}}
    g["dec"] = {"class_type": "VAEDecode", "inputs": {"samples": ["ks", 0], "vae": ["ckpt", 2]}}
    g["save"] = {"class_type": "SaveImage", "inputs": {"images": ["dec", 0], "filename_prefix": prefix}}
    files, sec = run(g); return files[0], seed

WAN_NEG = "blurry, low quality, distorted, deformed, extra limbs, bad anatomy, flickering, jitter, text, watermark, ugly, static image, disembodied hands, arms reaching in from the edge, extra arms, motorbike, scooter, bicycle, vehicle driving in, people walking into the frame"
def gen_shot(image, prompt, out_mp4, seed=None, width=None, height=None, frames=81, fps=16):
    seed = random.randint(0, 2**31 - 1) if seed is None else seed
    width, height = width or (832 if W > H else 480), height or (480 if W > H else 832)
    g = {
        "hi": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": f"Wan2.2-I2V-A14B-HighNoise-{QUANT}.gguf"}},
        "lo": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": f"Wan2.2-I2V-A14B-LowNoise-{QUANT}.gguf"}},
        "hil": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["hi", 0], "lora_name": "wan22_i2v_lightning_high.safetensors", "strength_model": 1.0}},
        "lol": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["lo", 0], "lora_name": "wan22_i2v_lightning_low.safetensors", "strength_model": 1.0}},
        "his": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["hil", 0], "shift": 5.0}},
        "los": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["lol", 0], "shift": 5.0}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan"}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["clip", 0]}},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"text": WAN_NEG, "clip": ["clip", 0]}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
        "img": {"class_type": "LoadImage", "inputs": {"image": to_input(image)}},
        "i2v": {"class_type": "WanImageToVideo", "inputs": {"positive": ["pos", 0], "negative": ["neg", 0], "vae": ["vae", 0],
                "width": width, "height": height, "length": frames, "batch_size": 1, "start_image": ["img", 0]}},
        "k1": {"class_type": "KSamplerAdvanced", "inputs": {"model": ["his", 0], "add_noise": "enable", "noise_seed": seed,
               "steps": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "positive": ["i2v", 0],
               "negative": ["i2v", 1], "latent_image": ["i2v", 2], "start_at_step": 0, "end_at_step": 2,
               "return_with_leftover_noise": "enable"}},
        "k2": {"class_type": "KSamplerAdvanced", "inputs": {"model": ["los", 0], "add_noise": "disable", "noise_seed": seed,
               "steps": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "positive": ["i2v", 0],
               "negative": ["i2v", 1], "latent_image": ["k1", 0], "start_at_step": 2, "end_at_step": 10000,
               "return_with_leftover_noise": "disable"}},
        "dec": {"class_type": "VAEDecode", "inputs": {"samples": ["k2", 0], "vae": ["vae", 0]}},
        "save": {"class_type": "SaveImage", "inputs": {"images": ["dec", 0], "filename_prefix": f"D_{seed}/f"}},
    }
    files, sec = run(g)
    seq = f"/tmp/seq_{seed}"; os.makedirs(seq, exist_ok=True)
    for i, f in enumerate(sorted(files)): shutil.copy(f, f"{seq}/{i:04d}.png")
    sh(f'"{ffmpeg_bin()}" -y -loglevel error -framerate {fps} -i "{seq}/%04d.png" -c:v libx264 -crf 16 -pix_fmt yuv420p "{out_mp4}"')
    shutil.rmtree(seq, ignore_errors=True)
    return seed, sec

def ffmpeg_bin():
    p = shutil.which("ffmpeg")
    if p: return p
    import imageio_ffmpeg; return imageio_ffmpeg.get_ffmpeg_exe()

# ---------- keyframes: plate + approved character cutouts, then a light harmonising pass ----------
W, H = 768, 1344          # portrait (Shorts); set_orientation() switches to 1344x768 for 16:9 episodes
def set_orientation(landscape):
    global W, H
    W, H = (1344, 768) if landscape else (768, 1344)
    set_video_size(landscape)
PROP_FILES = {}     # prop key -> cutout png made for this episode (make_props)
def cutout(char, expr=None, flip=False):
    """Approved cutout <char>_<expr>_cut.png (falls back to the neutral <char>_cut.png); 'prop:<key>' = an episode prop."""
    if char.startswith("prop:"):
        p = PROP_FILES.get(char[5:]) or find_input(f"prop_{char[5:]}_cut")
        if not p: raise RuntimeError(f"prop '{char[5:]}' was not made")
    else:
        p = (find_input(f"{char}_{expr}_cut") if expr else None) or find_input(f"{char}_cut")
    rgba = Image.open(p).convert("RGBA"); rgba = rgba.crop(rgba.getbbox())
    return rgba.transpose(Image.FLIP_LEFT_RIGHT) if flip else rgba

def _place(bg, ch, h_ratio, cx, foot_y, shadow):
    s = (H * h_ratio) / ch.height
    if ch.width * s > W * 0.9: s = W * 0.9 / ch.width
    ch = ch.resize((max(1, int(ch.width * s)), max(1, int(ch.height * s))), Image.LANCZOS)
    x, y = int(W * cx - ch.width / 2), int(H * foot_y - ch.height)
    if shadow > 0:
        sm = Image.new("L", (W, H), 0)
        ImageDraw.Draw(sm).ellipse([x + ch.width * 0.12, H * foot_y - ch.height * 0.035,
                                    x + ch.width * 0.88, H * foot_y + ch.height * 0.035], fill=int(255 * shadow))
        bg = Image.composite(Image.new("RGB", (W, H), (25, 25, 35)), bg, sm.filter(ImageFilter.GaussianBlur(14)))
    a = np.array(ch.split()[-1]).astype(np.float32) / 255
    blur = np.array(Image.fromarray((a * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(6))).astype(np.float32) / 255
    edge = np.clip((a - blur) * 3, 0, 1)[..., None]
    rgb = np.array(ch.convert("RGB")).astype(np.float32)
    region = np.array(bg.filter(ImageFilter.GaussianBlur(20)).crop((x, y, x + ch.width, y + ch.height))).astype(np.float32)
    rgb = rgb * (1 - edge * 0.35) + region * edge * 0.35       # light wrap: the scene's colour on the rim
    ch2 = Image.fromarray(rgb.clip(0, 255).astype(np.uint8)).convert("RGBA"); ch2.putalpha(ch.split()[-1])
    bg.paste(ch2, (x, y), ch2)
    return bg

def composite(plate, members):
    """members: list of dicts {char, expr?, flip?, place{h,cx,foot,shadow}} drawn back (smaller foot) to front."""
    bg = Image.open(plate).convert("RGB").resize((W, H))
    for m in sorted(members, key=lambda m: m["place"]["foot"]):
        bg = _place(bg, cutout(m["char"], m.get("expr"), m.get("flip", False)), m["place"]["h"], m["place"]["cx"],
                    m["place"]["foot"], m["place"]["shadow"])
    return bg

def shot_members(shot):
    """A shot has one 'char' (+expr/flip/place) or a 'cast' list of such entries, plus optional 'props'
    [{prop, place, flip?}] that are composited like characters (no 'char' at all = an empty scene)."""
    base = {"h": 0.5, "cx": 0.5, "foot": 0.86, "shadow": 0.4}
    items = list(shot.get("cast") or ([{"char": shot["char"], "expr": shot.get("expr"), "flip": shot.get("flip", False),
                                        "place": shot.get("place", {})}] if shot.get("char") else []))
    items += [{"char": "prop:" + p["prop"], "flip": p.get("flip", False), "place": p.get("place", {})} for p in shot.get("props", [])]
    return [{**m, "place": {**base, **m.get("place", {})}} for m in items]

CAMERA_WORDS = re.compile(r"\bcamera (tracks|follows|moves|pans|pulls|pushes|tilts|circles|zooms)\b", re.I)

FEMALE_CHARS = {"wife", "grandma", "daughter", "jmom", "wm", "nurse", "teacher_f", "vmom"}

def wan_prompt(s):
    """Wan runs at cfg 1: the negative prompt does nothing and every word here pulls. Only what should be seen."""
    steady = "" if CAMERA_WORDS.search(s["motion"]) else ", the camera stays still"
    # The count matters: "these characters ... they" with ONE man made Wan add more men (SH09 S3/S6/S9/S12: suited clones
    # walked in). Say how many there are, singular for one.
    n = len([m for m in shot_members(s) if not m["char"].startswith("prop:")])
    if n == 1:
        # SH15 S11: this said "he ... his hands" for the sleeping WIFE, and Wan walked a man in with a teacup (twice).
        ch0 = [m for m in shot_members(s) if not m["char"].startswith("prop:")][0]["char"]
        fem = ch0 in FEMALE_CHARS or ch0.startswith(("wife", "grandma", "daughter", "jmom", "wm", "girl", "woman"))
        he, his = ("she", "her") if fem else ("he", "his")
        who = ("only one person is in the picture the whole time, the same face and design as in the first frame, "
               f"{he} stays where {he} is and what {he} holds stays in {his} hands")
    elif n > 1:
        num = {2: "two", 3: "three", 4: "four", 5: "five"}.get(n, str(n))
        who = (f"only these {num} people are in the picture the whole time, the same faces and designs as in the first frame, "
               "they stay where they stand and what they hold stays in their hands")
    else:
        who = "the same place as in the first frame, nobody is in the picture"
    return (split_neg(s["motion"])[0] + steady + ", one continuous shot in the same place, " + who
            + ", pixar style 3d animation, smooth natural motion, cinematic")

def members_mask(shot, grow=0.09, extra=(), soft=True):
    """Where the characters are in the keyframe (their real cutout shapes, placed exactly as composite() does), grown by
    `grow` of each character's size so arms, bending and small steps stay inside, plus extra zones [x0,y0,x1,y1] (0-1)
    where background motion is wanted (a bus pulling away, lights switching on). Soft edged. L mode, W x H."""
    m = Image.new("L", (W, H), 0)
    for mem in shot_members(shot):
        ch = cutout(mem["char"], mem.get("expr"), mem.get("flip", False)); pl = mem["place"]
        s_ = (H * pl["h"]) / ch.height
        if ch.width * s_ > W * 0.9: s_ = W * 0.9 / ch.width
        ch = ch.resize((max(1, int(ch.width * s_)), max(1, int(ch.height * s_))), Image.LANCZOS)
        x, y = int(W * pl["cx"] - ch.width / 2), int(H * pl["foot"] - ch.height)
        a = ch.split()[-1].point(lambda v: 255 if v > 20 else 0)
        g = max(8, int(grow * ch.height))   # by height: a wide bed cutout must not swallow the clock next to it (SH08 S14)
        pad = Image.new("L", (ch.width + 2 * g, ch.height + 2 * g), 0); pad.paste(a, (g, g))
        # dilate on a 1/8 image (a big MaxFilter at full size takes minutes), then back up
        sm = pad.resize((max(1, pad.width // 8), max(1, pad.height // 8)), Image.BILINEAR).point(lambda v: 255 if v > 10 else 0)
        sm = sm.filter(ImageFilter.MaxFilter(2 * max(1, g // 8) + 1))
        pad = sm.resize(pad.size, Image.BILINEAR).point(lambda v: 255 if v > 127 else 0)
        m.paste(255, (x - g, y - g), pad)
    d = ImageDraw.Draw(m)
    for z in extra: d.rectangle([z[0] * W, z[1] * H, z[2] * W, z[3] * H], fill=255)
    for z in shot.get("freeze_zones", []): d.rectangle([z[0] * W, z[1] * H, z[2] * W, z[3] * H], fill=0)   # always the keyframe (a clock face)
    return m.filter(ImageFilter.GaussianBlur(18)) if soft else m

TRACK_SCRIPT = r'''
import sys, numpy as np
from scipy import ndimage
from PIL import Image
from rembg import remove, new_session
import cv2
frames = np.load(sys.argv[1]); seed = np.load(sys.argv[2]) > 127; out = sys.argv[3]; strict = len(sys.argv) > 4
T, h, w, _ = frames.shape; ses = new_session("isnet-general-use")
reach = ndimage.generate_binary_structure(2, 1); near = max(3, int(0.04 * h))
prev = seed; masks = np.zeros((T, h, w), np.uint8); alphas = np.zeros((T, h, w), np.uint8); helds = np.zeros((T, h, w), np.uint8)
for t in range(T):
    a = np.array(remove(Image.fromarray(frames[t]), session=ses, only_mask=True)); fg = a > 100
    lab, n = ndimage.label(fg)
    zone = ndimage.binary_dilation(prev, reach, iterations=near)
    keep = np.zeros_like(fg)
    for i in range(1, n + 1):   # only shapes that continue a character from the frame before; a new shape is a new person
        c = lab == i
        if (c & zone).sum() > 0.3 * c.sum(): keep |= c
    keep &= ndimage.binary_dilation(prev, reach, iterations=3 * near)   # a shape that grew into the background is cut back (3x: a cup lowered fast was cut off at 2x, SH09 S14)
    far_new = keep & ~ndimage.binary_dilation(prev, reach, iterations=near)
    if far_new.sum() > 0.2 * prev.sum():   # a whole new body arrived in one frame (SH09 S14: a second coffee man stepped in beside M) - only small moves are followed
        keep &= ndimage.binary_dilation(prev, reach, iterations=near)
    if keep.sum() < 0.3 * prev.sum() and not strict: keep = prev   # the cut-out missed this frame: keep the last good one
    if t == 0 and not strict: keep = keep | seed   # the first frame is the approved keyframe: its full cut-out (phone included) is the truth
    if t and not strict:
        # The character's own shape carried along by the picture's motion (optical flow from the frame before). The cut-out
        # model misses a phone held against the background or a motion-blurred hand (SH09 S3: phone and hand vanished);
        # following last frame's shape keeps them solid without taking in background Wan redrew next to the body.
        g0 = cv2.cvtColor(frames[t], cv2.COLOR_RGB2GRAY); g1 = cv2.cvtColor(frames[t - 1], cv2.COLOR_RGB2GRAY)
        fl = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 4, 21, 4, 7, 1.5, 0)
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        wp = cv2.remap(prev.astype(np.float32), gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_LINEAR) > 0.5
        keep = keep | (wp & ndimage.binary_dilation(keep, reach, iterations=2 * near))

    masks[t] = keep * 255; prev = keep
    # the cut-out's own soft edge: a motion-blurred hand or hair is half-transparent foreground (a 30-100), attached to
    # the body and close to it. The video's background never gets in: it is 0 there (SH09: a block of window blinds
    # behind M's head moved with him when the "differs from the plate" test took it as part of him)
    rim = ndimage.binary_dilation(keep, reach, iterations=max(2, int(0.025 * h))) & (a > 30)
    rl, rn = ndimage.label(rim | keep)
    soft = np.isin(rl, np.unique(rl[keep])[1:]) if rn else keep
    # inside what is kept the character is solid (a frame where the cut-out missed him and the last mask was kept must not
    # make him see-through); only the 1-2 px rim outside takes the cut-out's soft value
    # What he holds: the cut-out model gives a plate, a cup or a stretched hand only half alpha (60-150), so the solid mask
    # dropped it and the plate was laid over it - a salad plate and both hands cut off (SH10 S9, S13, user report). A
    # piece with a > 60 that touches the body, within 3x the near distance, is his and is shown solid.
    held = ndimage.binary_dilation(keep, reach, iterations=3 * near) & (a > 60)
    hl, hn = ndimage.label(held | keep)
    held = (np.isin(hl, np.unique(hl[keep])[1:]) & held) if hn else np.zeros_like(keep)
    held = ndimage.binary_opening(held, iterations=1)
    alphas[t] = np.maximum(np.where(soft, a, 0), ndimage.binary_erosion(keep, iterations=1) * 255).astype(np.uint8)
    helds[t] = np.where(held, a, 0)   # judged later against the clean plate: a held plate is new, a slide behind him is not
np.save(out, masks); np.save(out.replace(".npy", "_a.npy"), alphas); np.save(out.replace(".npy", "_h.npy"), helds)
'''

TRACK_ALPHA = {}

SAM_SCRIPT = r'''
# SAM 2 video segmentation: the keyframe's character silhouettes (each character one object) are given on frame 0 and
# followed through the clip by a model made for exactly this (arms, hair, held things move with the person; a slide or a
# sofa touching him is a different object). Writes per-frame soft masks (0-255).
import sys, os, numpy as np, torch
from PIL import Image
from scipy import ndimage
from sam2.sam2_video_predictor import SAM2VideoPredictor
frames = np.load(sys.argv[1]); seed = np.load(sys.argv[2]) > 127; out = sys.argv[3]
dev = "cuda" if torch.cuda.is_available() else "cpu"
pred = SAM2VideoPredictor.from_pretrained(os.environ.get("SAM2_MODEL", "facebook/sam2.1-hiera-small"), device=dev)
d = "/tmp/sam_frames"; os.makedirs(d, exist_ok=True)
for f in os.listdir(d): os.remove(os.path.join(d, f))
for i, f in enumerate(frames): Image.fromarray(f).save(f"{d}/{i:05d}.jpg", quality=95)
lab, n = ndimage.label(seed)
objs = [lab == k for k in range(1, n + 1) if (lab == k).sum() > 0.002 * seed.size]
T, h, w = frames.shape[:3]; res = np.zeros((T, h, w), np.float32)
with torch.inference_mode(), torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
    st = pred.init_state(video_path=d)
    for k, m in enumerate(objs): pred.add_new_mask(st, frame_idx=0, obj_id=k + 1, mask=m)
    for fi, ids, logits in pred.propagate_in_video(st):
        p = torch.sigmoid(logits[:, 0].float()).cpu().numpy()   # (objects, h, w)
        res[fi] = p.max(0)
np.save(out, (res * 255).astype(np.uint8))
'''

SAM_USED = {}


def solid_matte(sm, f, plate):
    """bg_lock v7 matte: the character is either fully there or not there - never see-through.
    The soft SAM 2 alpha used as a blend weight left a fast-moving hand half transparent over the plate (SH11 S12: a
    shopping bag showed through his waving hand; user 2026-12-14: 'blurred or translucent between character and
    background'). SAM 2 loses confidence on motion-blurred limbs, so its 0.3-0.7 values sit exactly on moving parts.
    Now one opaque cut at 0.4 (see below), small holes filled; the edge is only the 1-2 px the upscale to
    the keyframe size gives. Tried and dropped: adding pieces next to the body that differ from the clean plate - the
    plate behind a character is painted in, so Wan's own background there differs too and stuck to him as seams
    (relock SH11 S7 slide, S12 car trunk by his ear)."""
    from scipy import ndimage as nd
    core = sm > 102
    if not core.any(): return np.zeros(sm.shape, np.float32)
    # Only small holes are filled: an arm raised to the head closes a loop, and filling it showed the video's own
    # background inside the loop as a blob beside his head (SH12 S15). Cut at 0.4, not 0.3: at 0.3 the halo around a fast
    # hand came in and broke the bus pole next to it (SH12 S6).
    holes = nd.binary_fill_holes(core) & ~core
    lab, n = nd.label(holes)
    if n:
        sz = nd.sum(holes, lab, range(1, n + 1))
        core |= np.isin(lab, [k + 1 for k in range(n) if sz[k] <= 0.0008 * core.size])
    core = nd.binary_opening(core, iterations=1)   # specks, not limbs
    return core.astype(np.float32)

def sam_track(frames, seed):
    """Soft per-frame masks of the keyframe's characters from SAM 2, or None when it cannot run here."""
    try:
        import importlib.util
        py = sys.executable
        if importlib.util.find_spec("sam2") is None:
            r = subprocess.run([py, "-m", "pip", "install", "-q", "sam2", "huggingface_hub"], capture_output=True, text=True)
            if r.returncode: print("sam2 install failed:", r.stderr[-500:]); return None
        np.save("/tmp/sam_frames.npy", frames); np.save("/tmp/sam_seed.npy", seed)
        open("/tmp/sam_run.py", "w").write(SAM_SCRIPT)
        if os.path.exists("/tmp/sam_masks.npy"): os.remove("/tmp/sam_masks.npy")
        r = subprocess.run([py, "/tmp/sam_run.py", "/tmp/sam_frames.npy", "/tmp/sam_seed.npy", "/tmp/sam_masks.npy"], capture_output=True, text=True)
        if r.returncode: print("sam2 failed:", r.stderr[-1500:]); return None
        return np.load("/tmp/sam_masks.npy")
    except Exception as ex:
        print("sam2 error:", ex); return None

def track_members(frames, seed, strict=False):
    """Per-frame character masks: rembg finds the foreground in every frame, and only the shapes that continue the
    characters of the keyframe (frame by frame) are kept. A running man is followed across the frame; a passer-by the
    video model invents is a new shape and stays out (SH08 S5: a fixed keyframe mask either cut the runner or let a
    whole street of background through)."""
    py = venv("rbg", ["rembg[cpu]", "opencv-python-headless"])
    for f in ("/tmp/trk_masks.npy", "/tmp/trk_masks_a.npy", "/tmp/trk_masks_h.npy"):
        if os.path.exists(f): os.remove(f)
    np.save("/tmp/trk_frames.npy", frames); np.save("/tmp/trk_seed.npy", seed)
    open("/tmp/track_run.py", "w").write(TRACK_SCRIPT)
    r = subprocess.run([py, "/tmp/track_run.py", "/tmp/trk_frames.npy", "/tmp/trk_seed.npy", "/tmp/trk_masks.npy"] + (["strict"] if strict else []), capture_output=True, text=True)
    if r.returncode: print(r.stderr[-3000:]); return None
    TRACK_ALPHA["last"] = np.load("/tmp/trk_masks_a.npy") if os.path.exists("/tmp/trk_masks_a.npy") else None
    TRACK_ALPHA["held"] = np.load("/tmp/trk_masks_h.npy") if os.path.exists("/tmp/trk_masks_h.npy") else None
    return np.load("/tmp/trk_masks.npy")

def lock_applies(shot):
    return not (shot.get("bg_lock") is False or CAMERA_WORDS.search(shot.get("motion", "")) or not shot_members(shot))

def make_clean_plate(shot, key_png):
    """The keyframe's background with the characters taken out. bg_lock shows it where a character was in the keyframe but
    no longer is in this frame (a head that bobs down while running, a step to the side); before, that spot came from the
    video and showed whatever Wan put there (SH08 S5 v4: a tree trunk flickering above the runner's head).
    Qwen-Image-Edit removes people with real background detail; plain SDXL masked repaint (the first try, v5) filled the
    hole with soft haze that showed as a blurry halo above the head. SDXL stays as the fallback."""
    if not lock_applies(shot): return None
    out = key_png.replace(".png", "_clean.png")
    import hashlib   # cached by keyframe + layout: a retake does not repaint it again (SH09: 16 x 4.3 min of Qwen per re-render)
    tag = hashlib.md5(open(key_png, "rb").read() + json.dumps(shot_members(shot), sort_keys=True).encode() + b"v3").hexdigest()[:16]
    cdir = os.environ.get("STUDIO_PLATES"); cached = f"{cdir}/{tag}.png" if cdir else None
    if cached and os.path.exists(cached):
        shutil.copy(cached, out); log("clean plate", shot["id"], "cached"); return out
    if shot.get("plate_image") and os.path.exists(out): return out   # approved plate copied in with the keyframe
    kim = Image.open(key_png).convert("RGB")
    m = members_mask(shot, 0.08, soft=False).resize(kim.size, Image.NEAREST)
    try:
        ensure("edit")
        # The place is named from the plan. The old fixed words "the same street, buildings, trees" (written for SH08's street
        # scenes) made Qwen paint a tree-lined street into a hospital hallway, a kitchen and a hall (SH10 S1, S2, S12).
        place = split_neg(shot["plate"])[0]
        f, _, _ = gen_edit(key_png, "Remove all the people from the picture completely and fill the space where they stood with "
                           f"what is behind them in this same room or place ({place}): the same walls, floor, furniture and light, "
                           "continuing the lines and colours around them. Keep everything else exactly the same.", prefix=f"C_{shot['id']}")
        how = "qwen"
    except Exception as ex:
        log("clean plate: qwen edit failed, SDXL instead:", ex)
        ensure("image")
        mp = f"/tmp/cleanmask_{shot['id']}.png"; m.convert("RGB").save(mp)
        plate, pneg = split_neg(shot["plate"]); pneg = (", " + pneg) if pneg else ""
        f, _ = gen_image(f"{plate}, empty background, {PLATE_STYLE}", neg=PLATE_NEG + ", man, woman, child, face, body, legs, suit, bag" + pneg,
                         w=kim.width, h=kim.height, init=key_png, mask=mp, denoise=1.0, prefix=f"C_{shot['id']}")
        how = "sdxl"
    gen = np.array(Image.open(f).convert("RGB").resize(kim.size, Image.LANCZOS)).astype(np.float32)
    k = np.array(kim).astype(np.float32); out_m = np.array(m) < 128
    gen += (k[out_m].mean(0) - gen[out_m].mean(0))   # same overall colour as the keyframe around the hole
    # Seam-aware cut (plates v3): the repaint redraws the whole picture, and things next to the people come back in a
    # slightly different place (SH11 S7: the slide behind M's head). Cutting the repaint in exactly at the silhouette left
    # a broken slide edge that showed whenever he moved - the "blurred / overlapping" outline the user kept seeing.
    # Now every repainted piece that differs from the keyframe AND touches the silhouette comes in whole, so the cut
    # runs where the two pictures agree and no seam can show.
    from scipy import ndimage as _nd
    hole = np.array(m) >= 128
    d = np.abs(np.asarray(Image.fromarray(np.clip(gen, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2)), np.float32)
               - np.asarray(kim.filter(ImageFilter.GaussianBlur(2)), np.float32)).mean(2)
    lab, n = _nd.label(d > 22)
    if n:
        touch = np.unique(lab[_nd.binary_dilation(hole, iterations=6)]); touch = touch[touch > 0]
        grow = np.isin(lab, touch) & (_nd.distance_transform_edt(~hole) < 0.12 * kim.height)   # never a far-away repaint
        hole = _nd.binary_closing(hole | grow, iterations=3)
    hole = _nd.binary_dilation(hole, iterations=3)
    m = Image.fromarray((hole * 255).astype(np.uint8))
    Image.fromarray(np.clip(gen, 0, 255).astype(np.uint8)).save(out.replace("_clean.png", "_repaint.png"))
    soft = np.array(m.filter(ImageFilter.GaussianBlur(3))).astype(np.float32)[..., None] / 255
    Image.fromarray(np.clip(k * (1 - soft) + gen * soft, 0, 255).astype(np.uint8)).save(out)
    if cached: os.makedirs(cdir, exist_ok=True); shutil.copy(out, cached)
    log("clean plate", shot["id"], how); return out

def video_bg_estimate(key, base):
    """What Wan's video shows as background: the keyframe, with the characters' own area filled in from around it
    (Wan starts from the keyframe, so an uncovered spot looks like the background next to it)."""
    import cv2
    k8 = np.clip(key, 0, 255).astype(np.uint8)
    from scipy import ndimage as nd
    hole = nd.binary_dilation(base, iterations=4).astype(np.uint8) * 255
    est = cv2.inpaint(k8, hole, 9, cv2.INPAINT_TELEA)
    return cv2.GaussianBlur(est, (0, 0), 1.5).astype(np.float32)

def cv2_blur(f):
    import cv2
    return cv2.GaussianBlur(f, (0, 0), 1.2).astype(np.float32)

def hysteresis_matte(sm, f, bgest, plate=None):
    """bg_lock v8 matte (SH12 S15/S16): SAM 2's soft mask is coarse - the background around and between the people
    sits at 0.4-0.6 (blue ground blotches between the legs, a grey patch beside the head on the repainted plate).
    Sure core: alpha > 0.8. The 0.4-0.8 band joins only where the frame does NOT look like the video's background
    (keyframe background / its fill-in), and only pieces connected to the core. Still solid: never see-through."""
    import cv2
    from scipy import ndimage as nd
    core = sm > 217
    if not core.any(): return np.zeros(sm.shape, np.float32)
    fb = cv2.GaussianBlur(f, (0, 0), 1.2).astype(np.float32)
    notbg = np.abs(fb - bgest).mean(2) > 20
    if plate is not None: notbg &= np.abs(fb - plate).mean(2) > 20   # or like the clean plate's fill-in
    m = core | ((sm > 173) & notbg)
    lab, n = nd.label(m)
    if n:
        keep = np.unique(lab[core]); m = np.isin(lab, keep[keep > 0])
    holes = nd.binary_fill_holes(m) & ~m
    lab, n = nd.label(holes)
    if n:
        sz = nd.sum(holes, lab, range(1, n + 1))
        m |= np.isin(lab, [k + 1 for k in range(n) if sz[k] <= 0.0008 * m.size])
    m = nd.binary_opening(m, iterations=1)
    return m.astype(np.float32)

def drop_bg_rim(a, f, keyLb, plateLb, outsideKey, h):
    """v7.2 (SH12 S15/S16): the clean plate is a repaint, so next to the people it can show something the keyframe did
    not (a cabinet where the key had bare wall, white snow where it had blue shade). Wan's video still shows the KEY's
    background there, and any background the matte takes in around a moving head or legs showed as a grey or blue patch
    on the plate. On the matte's rim, outside the keyframe silhouette, a pixel that looks like the keyframe background and
    not like the plate is that background: the plate is shown there instead."""
    from scipy import ndimage as nd
    core = a > 0.5
    if not core.any(): return a
    rim = core & ~nd.binary_erosion(core, iterations=max(4, int(0.035 * h))) & outsideKey
    if not rim.any(): return a
    fb = np.asarray(Image.fromarray(f).filter(ImageFilter.GaussianBlur(1.2)), np.float32)
    dk = np.abs(fb - keyLb).mean(2); dp = np.abs(fb - plateLb).mean(2)
    drop = rim & (dk < 16) & (dp > dk + 8)
    if not drop.any(): return a
    keep = nd.binary_opening(core & ~drop, iterations=1)
    return keep.astype(np.float32)

def bg_lock(shot, key_png, video):
    """Root fix for things the video model invents in the background (SH07/SH08: scooters, riders, a bicycle, a neon sign,
    doubled clock hands): every frame keeps the approved keyframe outside the characters' area; only the characters (and
    any 'move_zones') come from the video. Off for camera moves (the whole picture must move) or bg_lock: false."""
    if not lock_applies(shot):
        return False
    ff = ffmpeg_bin()
    pr = subprocess.run([ff, "-v", "error", "-i", video, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    probe = subprocess.run([ff, "-i", video], capture_output=True, text=True).stderr
    w, h = map(int, re.search(r", (\d{2,5})x(\d{2,5})", probe).groups())
    fps = float((re.search(r"(\d+(?:\.\d+)?) fps", probe) or [None, 16])[1])
    frames = np.frombuffer(pr, np.uint8).reshape(-1, h, w, 3)
    key = np.array(Image.open(key_png).convert("RGB").resize((w, h), Image.LANCZOS)).astype(np.float32)
    static = np.array(members_mask(shot, shot.get("lock_grow", 0.09), shot.get("move_zones", [])).resize((w, h), Image.BILINEAR)).astype(np.float32) / 255
    trk = None; alpha = None; held = None
    if shot.get("track", True):
        seed = np.array(members_mask(shot, 0.0, soft=False).resize((w, h), Image.NEAREST))
        sm = sam_track(frames, seed) if shot.get("tracker", "sam2") == "sam2" else None
        if sm is not None:
            # SAM 2 follows each character as one object (v6, SH11): its soft mask is the matte; nothing else is joined in
            trk = (sm > 127).astype(np.uint8) * 255; alpha = sm; held = None; SAM_USED["on"] = True
            log("bg lock: tracking with SAM 2")
        else:
            trk = track_members(frames, seed); alpha = TRACK_ALPHA.get("last"); held = TRACK_ALPHA.get("held"); SAM_USED["on"] = False
            log("bg lock: tracking", "ok" if trk is not None else "failed - fixed mask")
    # where the characters were in the keyframe must also come from the video (the keyframe has them there: a ghost)
    base = np.array(members_mask(shot, 0.01, soft=False).resize((w, h), Image.NEAREST)) > 127
    # characters may only move within reach of where they stand in the keyframe (they are told to stay): anything the
    # tracker follows further away is a new body Wan grew out of them (SH09 S9: M split into three men with piggy banks)
    reach_zone = np.array(members_mask(shot, shot.get("lock_reach", 0.3), soft=False).resize((w, h), Image.NEAREST)) > 127
    if trk is not None:
        trk = ((trk > 127) & reach_zone[None]).astype(np.uint8) * 255
        # a prop or limb the cut-out misses for a frame or two must not flash away: union with the neighbouring frames
        # (SH09 S14: the big cup vanished for one frame and the clean plate showed through)
        # (No union with the neighbouring frames any more: it showed the VIDEO where a moving arm or head had been a frame
        # earlier or would be a frame later - Wan's soft background trailing every motion, the "blurred outline" the user
        # saw on every moving character, SH11. The tracker carries lost pieces with optical flow instead.)
        if alpha is not None:
            alpha = np.where(reach_zone[None], alpha, 0)
    zones = Image.new("L", (W, H), 0); dz = ImageDraw.Draw(zones)
    for z in shot.get("move_zones", []): dz.rectangle([z[0] * W, z[1] * H, z[2] * W, z[3] * H], fill=255)
    zones = np.array(zones.resize((w, h), Image.NEAREST)) > 127
    frz = Image.new("L", (W, H), 0); dz = ImageDraw.Draw(frz)
    for z in shot.get("freeze_zones", []): dz.rectangle([z[0] * W, z[1] * H, z[2] * W, z[3] * H], fill=255)
    frz = np.array(frz.resize((w, h), Image.NEAREST)) > 127
    g = max(2, int(0.025 * h))
    out = np.empty_like(frames)
    # Where the characters stand in the keyframe always comes from the video (the keyframe has them drawn there). Tried
    # freezing that area once the characters left (a "clean plate" from the video): motion blur outside the cut-out got
    # frozen into patchy smears. The real fix is that characters stay in the picture: the motion says so, and a shot whose
    # tracked characters shrink away is failed below and made again (SH08 S5 v3: both ran out, a stranger walked in).
    plate = key; use_base = True
    cp = key_png.replace(".png", "_clean.png")
    if trk is not None and os.path.exists(cp):
        clean = np.array(Image.open(cp).convert("RGB").resize((w, h), Image.LANCZOS))
        # accepted when the characters' area really changed (the people were painted out). The old test ran the cut-out
        # model on the plate and refused it whenever furniture behind the person looked like a "shape" - most plates were
        # refused and the video's moving background showed around the characters
        sd = seed > 127
        if (np.abs(clean.astype(np.float32) - key).mean(2)[sd] > 25).mean() > 0.6:
            plate = clean.astype(np.float32); use_base = False   # outside the characters' area it is the keyframe pixel for pixel already
            log("bg lock: clean plate behind the characters")
        else: log("bg lock: clean plate still shows a character - video used there")
    # "Anything near a character that differs from the plate is the character" (8% of the height around him) took in
    # background Wan redrew next to the body - blinds, chair legs - which moved and blurred with him (user, SH09). Now only
    # inside the keyframe's own silhouette, barely grown: there a difference from the clean plate is the character or
    # what he holds (SH09 S3: the phone edge the tracker lost), never a band of background.
    # Composite at the keyframe's own resolution (768x1344), not the video's 480x832: the approved background stays as sharp
    # as it was drawn; only the characters are scaled up from the video. Compositing at 480p softened everything and the
    # 4x-downscaled masks left stair-step edges (SH11).
    KH, KW = Image.open(key_png).size[::-1]
    keyH = np.array(Image.open(key_png).convert("RGB")).astype(np.float32)
    plateH = keyH if use_base else np.array(Image.open(cp).convert("RGB").resize((KW, KH), Image.LANCZOS)).astype(np.float32)
    plateL = plate   # the plate at video size, for the held-piece test
    plateLb = np.asarray(Image.fromarray(np.clip(plate, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)), np.float32)
    from scipy import ndimage as _nd0
    keyLb = np.asarray(Image.fromarray(np.clip(key, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)), np.float32)
    outsideKey = ~_nd0.binary_dilation(base, iterations=2)
    bgEst = video_bg_estimate(key, base)
    ownCore = _nd0.binary_erosion(np.array(members_mask(shot, 0.0, soft=False).resize((w, h), Image.NEAREST)) > 127, iterations=3)
    up = lambda a: np.array(Image.fromarray(a).resize((KW, KH), Image.BILINEAR))
    zonesH = up(zones.astype(np.uint8) * 255).astype(np.float32) / 255; frzH = up(frz.astype(np.uint8) * 255) > 127
    baseH = up((base & use_base).astype(np.uint8) * 255).astype(np.float32) / 255
    staticH = up((static * 255).astype(np.uint8)).astype(np.float32) / 255
    out = np.empty((len(frames), KH, KW, 3), np.uint8)
    for i, f in enumerate(frames):
        fH = np.array(Image.fromarray(f).resize((KW, KH), Image.LANCZOS)).astype(np.float32)
        if trk is None: m = staticH
        else:
            # The matte is the cut-out's own alpha of THIS frame only. Its outermost rim (alpha < ~25%) is mostly Wan's
            # background mixed in - pulled in so the plate, not a soft video band, meets the character.
            a = alpha[i].astype(np.float32) / 255 if alpha is not None else (trk[i] > 127).astype(np.float32)
            if held is not None and held[i].any():
                # A half-alpha piece touching the body counts only where it is NOT the background: a plate in his hands
                # differs from the clean plate, the slide or sofa right behind him does not (SH11 S7: the slide next to
                # M came from the video, blurred, and showed a seam at the freeze zone)
                from scipy import ndimage as _nd
                hm = (held[i] > 60) & (np.abs(f.astype(np.float32) - plateL).mean(2) > 45)
                lab, n_ = _nd.label(hm)
                if n_:
                    md = _nd.mean(np.abs(f.astype(np.float32) - plateL).mean(2), lab, range(1, n_ + 1))
                    hm = np.isin(lab, [k + 1 for k, v in enumerate(md) if v > 60])
                    a = np.maximum(a, np.where(hm, np.maximum(held[i].astype(np.float32) / 255, 0.85), 0))
            if SAM_USED.get("on") and alpha is not None and not shot.get("soft_matte"):
                a = solid_matte(alpha[i], f, plateL)   # v7: no see-through limbs
                a0_ = a
                if not shot.get("matte_v7"): a = hysteresis_matte(alpha[i], f, bgEst, None if use_base else plateLb)   # v8
                # v9 (SH15 S4/S10/S15, user: "transparent husband"): SAM 2's alpha drops the dark trousers and the brown
                # briefcase against a rug or chair legs, and the clean plate showed through them - see-through legs/props.
                # Inside the keyframe's own (slightly shrunk) silhouette, a pixel that differs from the clean plate is the
                # character or what he holds: always solid there.
                if not use_base and not shot.get("matte_v8"):
                    dpl = np.abs(cv2_blur(f) - plateLb).mean(2)
                    a = np.maximum(a, (ownCore & (dpl > 28)).astype(np.float32))
                dd = os.environ.get("BGLOCK_DUMP")
                if dd and i in (len(frames) // 4, len(frames) // 2):   # matte debugging (relock): SAM alpha | solid | after rim drop
                    Image.fromarray(np.concatenate([alpha[i].astype(np.uint8), (a0_ * 255).astype(np.uint8), (a * 255).astype(np.uint8),
                                                    (outsideKey * 255).astype(np.uint8)], 1)).save(f"{dd}/{shot['id']}_m{i}.png")
            else:
                a = np.clip((a - 0.22) / 0.6, 0, 1)
            m = np.maximum.reduce([up((a * 255).astype(np.uint8)).astype(np.float32) / 255, zonesH, baseH])
            if held is not None or alpha is None or not SAM_USED.get("on"):
                m[frzH] = 0   # a freeze zone always shows the keyframe (a clock face, a swing set) - with the old cut-out tracker
            # (with SAM 2 the matte is only the character: the plate is static everywhere else already, and a freeze zone
            # cut through an ear that moved into it, SH11 S7)
        m = m[..., None]; wbg = 1 - m
        # follow the model's slow colour/light drift so the seam does not show
        shift = np.clip(((fH - plateH) * wbg).sum((0, 1)) / max(1.0, float(wbg.sum())), -12, 12)
        out[i] = np.clip(fH * m + (plateH + shift) * wbg, 0, 255).astype(np.uint8)
    if trk is not None:   # characters must stay in the picture: a shot that ends on an empty street is not the scene
        a0 = max(1.0, float((trk[:4] > 127).sum((1, 2)).mean())); a1 = float((trk[-8:] > 127).sum((1, 2)).mean())
        # each character on its own: one can leave while another grows and the total stays the same (SH09 S9: the girl
        # walked out while M stepped to the centre)
        for mem in shot_members(shot):
            if mem["char"].startswith("prop:"): continue
            own = np.array(members_mask({"cast": [mem]}, 0.15, soft=False).resize((w, h), Image.NEAREST)) > 127
            # height of the character (top of head to feet) and where he stands, not mask area: raising an arm with a
            # phone doubled the area and failed honest shots 3 times (SH09 S3/S6 re-render) - walking up to the camera
            # changes the height, walking out changes the area and position
            def hy(t):
                rows = np.where(((trk[t] > 127) & own).any(1))[0]; cols = np.where(((trk[t] > 127) & own).any(0))[0]
                return (rows[-1] - rows[0], cols.mean(), ((trk[t] > 127) & own).sum()) if len(rows) else (0, 0, 0)
            s0 = [hy(t) for t in range(min(4, len(trk)))]; s1 = [hy(t) for t in range(max(0, len(trk) - 8), len(trk))]
            h0 = max(1.0, np.mean([x[0] for x in s0])); h1 = np.mean([x[0] for x in s1])
            a0m = max(1.0, np.mean([x[2] for x in s0])); a1m = np.mean([x[2] for x in s1])
            dx = abs(np.mean([x[1] for x in s1]) - np.mean([x[1] for x in s0])) / w
            if a1m < 0.45 * a0m or h1 > 1.35 * h0 or h1 < 0.6 * h0 or dx > 0.2:
                shot["_lock_problem"] = f"{mem['char']} does not stay in place (height {h1 / h0:.0%}, area {a1m / a0m:.0%}, moved {dx:.0%})"
        if shot.get("_lock_problem"): pass
        elif a1 < 0.6 * a0:
            shot["_lock_problem"] = f"the characters leave the picture (end area {a1 / a0:.0%} of start)"
        # (walking up to the camera is caught per character by height above; total area also grows with an arm gesture)
        if shot.get("_lock_problem"): log("bg lock:", shot["_lock_problem"])
    raw = video[:-4] + "_raw.mp4"
    shutil.copy(video, raw)   # the untouched Wan output (latest take): bg_lock can be redone later without the GPU
    tmp = video + ".lock.mp4"
    subprocess.run([ff, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{KW}x{KH}", "-r", str(fps), "-i", "-",
                    "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", tmp], input=out.tobytes(), check=True)
    os.replace(tmp, video)
    log("bg lock", shot["id"])
    return True

PROP_STYLE = ("single object, centered, whole object fully in frame, isolated on a plain light grey studio background, "
              "3d render, pixar style animated movie prop, glossy, soft studio light, high detail")
PROP_NEG = ("character, animal, creature, face, eyes, person, hands, text, watermark, logo, several objects, cropped, cut off, "
            "2d, flat, illustration, lowres, blurry, dark background, shadow on wall")
def make_props(spec, shots, out_dir):
    """Generate each prop the given shots use (SDXL on grey) and cut it out (rembg). Seeded by name: retakes match."""
    import zlib
    used = {p["prop"] for s in shots for p in s.get("props", [])}
    os.makedirs(out_dir, exist_ok=True)
    for key in sorted(used):
        dst = f"{out_dir}/prop_{key}_cut.png"
        if not os.path.exists(dst):
            seed = spec.get("prop_seeds", {}).get(key, zlib.crc32(key.encode()) & 0x7fffffff)
            f, _ = gen_image(f"{spec['props'][key]}, {PROP_STYLE}", neg=PROP_NEG, w=1024, h=1024, seed=seed, prefix=f"PR_{key}")
            shutil.copy(f, dst.replace("_cut.png", "_raw.png")); make_cutout(f, dst)
            log("prop", key, seed)
        PROP_FILES[key] = dst
    return sorted(used)

def still_clip(png, out_mp4, dur=5.0):
    """A still keyframe as a clip (the edit adds the camera move): storybook / bedtime shots, ~1 GPU min instead of 20."""
    sh(f'"{ffmpeg_bin()}" -y -loglevel error -loop 1 -framerate 30 -t {dur + 0.1:.2f} -i "{png}" '
       f'-vf "scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},format=yuv420p" -c:v libx264 -crf 14 -pix_fmt yuv420p -preset veryfast "{out_mp4}"')

PLATE_OPEN = "the centre and foreground of the frame left open and uncluttered for the characters"
EXTRAS_STYLE = ("a few stylized 3d animated cartoon people in the background, soft focus, small in the frame, "
                "same pixar-like style, nobody in the centre")
def gen_plate(prompt, neg, seed, prefix, square=True):
    """Background plate. Tall SDXL frames (768x1344) often come out as stacked panels, worst in interiors, so by default the
    layout is drawn square (1024x1024, SDXL's home size) and then re-drawn at 9:16 from its centre crop (img2img keeps the layout)."""
    if not square or W > H:
        return gen_image(prompt, neg=neg, seed=seed, prefix=prefix)
    sq, sd = gen_image(prompt, neg=neg, w=1024, h=1024, seed=seed, prefix=prefix + "_sq")
    return gen_image(prompt, neg=neg, init=sq, denoise=0.45, seed=sd, prefix=prefix)

def split_neg(text):
    """'no bed, no glass doors' in a positive prompt makes SDXL draw a bed and glass (the words pull, 'no' does not):
    every 'no X' / 'without X' phrase is taken out of the prompt and goes to the negative prompt instead."""
    negs = []
    def take(m):
        negs.extend(x.strip() for x in re.split(r"\bor\b|\band\b", m.group(1)) if x.strip())
        return ""
    pos = re.sub(r"(?i)\b(?:no|without|nothing like)\s+([a-z][a-z \-]*?)(?=,|;|\.|$)", take, text)
    pos = re.sub(r"\s*,(\s*,)+", ",", pos).strip(" ,")
    negs = [n for n in dict.fromkeys(negs) if n not in ("one", "else", "other furniture")]
    return pos, ", ".join(negs)

def make_keyframe(shot, out_png, seed=None):
    members = [m for m in shot_members(shot) if m["char"].startswith("prop:") or find_input(f"{m['char']}_cut")]
    if len(members) < len(shot_members(shot)): log("skipped cast without a cutout yet:", [m["char"] for m in shot_members(shot) if m not in members])
    plate, pneg = split_neg(shot["plate"]); pneg = (", " + pneg) if pneg else ""
    if pneg: log("plate", shot["id"], "->", plate, "| negative:", pneg)
    if shot.get("extras"):   # passers-by, commuters, elderly people... drawn into the background plate
        neg = "text, watermark, 2d, flat, illustration, lowres, blurry, photo, photorealistic, person in the centre, object in the centre, " + PANELS_NEG
        pf, pseed = gen_plate(f"{plate}, {shot['extras']}, {EXTRAS_STYLE}, {PLATE_STYLE.replace('no characters, ', '')}",
                              neg + pneg, seed, f"P_{shot['id']}", shot.get("square_plate", True))
    else:
        pf, pseed = gen_plate(f"{plate}, {PLATE_OPEN}, {PLATE_STYLE}", PLATE_NEG + ", object in the centre" + pneg,
                              seed, f"P_{shot['id']}", shot.get("square_plate", True))
    comp = composite(pf, members)
    raw = out_png.replace(".png", "_raw.png"); comp.save(raw)
    who = "; ".join(BIBLE.get(m["char"], m["char"][5:].replace("_", " ")) for m in members)
    hf, _ = gen_image(f"{who}, {plate}, soft light with warm rim light, {STYLE_3D}", neg=NEG_3D + pneg,
                      init=raw, denoise=0.25, seed=pseed, prefix=f"H_{shot['id']}")
    shutil.copy(hf, out_png)
    return pseed

def gen_edit(image, instruction, seed=None, prefix="E", steps=4, cfg=1.0, megapixels=1.0):
    """Qwen-Image-Edit 2509 + 4-step Lightning LoRA: edit one image by an instruction."""
    seed = random.randint(0, 2**31 - 1) if seed is None else seed
    g = {
        "unet": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "qwen_edit_2509.gguf"}},
        "lora": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["unet", 0], "lora_name": "qwen_edit_lightning.safetensors", "strength_model": 1.0}},
        "ms": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["lora", 0], "shift": 3.0}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_2.5_vl_7b_fp8_scaled.safetensors", "type": "qwen_image"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
        "img": {"class_type": "LoadImage", "inputs": {"image": to_input(image)}},
        "scale": {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": ["img", 0], "upscale_method": "lanczos", "megapixels": megapixels}},
        "pos": {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {"clip": ["clip", 0], "prompt": instruction, "vae": ["vae", 0], "image1": ["scale", 0]}},
        "neg": {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {"clip": ["clip", 0], "prompt": "", "vae": ["vae", 0], "image1": ["scale", 0]}},
        "enc": {"class_type": "VAEEncode", "inputs": {"pixels": ["scale", 0], "vae": ["vae", 0]}},
        "ks": {"class_type": "KSampler", "inputs": {"model": ["ms", 0], "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": "euler",
               "scheduler": "simple", "positive": ["pos", 0], "negative": ["neg", 0], "latent_image": ["enc", 0], "denoise": 1.0}},
        "dec": {"class_type": "VAEDecode", "inputs": {"samples": ["ks", 0], "vae": ["vae", 0]}},
        "save": {"class_type": "SaveImage", "inputs": {"images": ["dec", 0], "filename_prefix": prefix}},
    }
    files, sec = run(g)
    im = np.array(Image.open(files[0]).convert("L"))
    if im.mean() < 8 or im.std() < 3:
        raise RuntimeError("Qwen edit returned a blank/black image (fp16 problem on this GPU?)")
    return files[0], seed, sec

# ---------- cast: expression candidates for each character (one-time, reviewed by a person) ----------
# Only the face is repainted (masked img2img, strong denoise); the body stays exactly the approved master.
EXPRESSIONS = {
    "sad": "crying sadly, big tears streaming down, sad droopy eyebrows, downturned trembling mouth",
    "laugh": "laughing out loud with joy, eyes closed as happy upturned arcs, wide open smiling mouth",
    "surprised": "very surprised, eyes wide open with tiny pupils, raised eyebrows, small round open mouth",
    "scared": "a little scared, worried eyebrows, wobbly frown, eyes looking sideways",
}
# face box per character, as fractions of the cutout's bounding box (x0, y0, x1, y1)
FACE_BOX = {"pip": (0.12, 0.0, 0.88, 0.42), "momo": (0.05, 0.0, 0.95, 0.75),
            "tock": (0.12, 0.0, 0.88, 0.45), "bibi": (0.15, 0.22, 0.85, 0.78)}
CAST_BG = (138, 143, 153)
NAMES = {"pip": "duckling", "momo": "pink frog", "tock": "baby turtle", "bibi": "little pink cloud", "m": "middle-aged office worker man",
         "wife": "woman", "son": "boy", "daughter": "little girl", "junior": "young office worker", "boss": "older manager", "friend": "chubby man",
         "grandma": "grandmother", "grandpa": "grandfather", "mh": "middle-aged man with round glasses in a grey knit cardigan",
         "jun": "young man in a grey hoodie", "wm": "woman in a beige blazer", "jmom": "older woman",
         "rider": "young delivery rider in a yellow jacket and yellow helmet", "nurse": "nurse in light blue scrubs",
         "student": "high school boy in a grey school blazer", "builder": "older construction worker in a white safety helmet",
         "vmom": "grey-haired market vegetable seller mother in a grey quilted jacket and apron", "son35": "man in a navy coat",
         "kidson": "little boy in a red puffer jacket", "fishman": "bald fish seller with glasses and a yellow apron"}
EDITS = {
    "sad": "Change only the facial expression: the {n} is crying sadly with big tears rolling down and a downturned mouth.",
    "laugh": "Change only the facial expression: the {n} is laughing out loud with joy, eyes squeezed shut into happy curves, mouth wide open.",
    "surprised": "Change only the facial expression: the {n} looks very surprised, eyes wide open, mouth in a small round O.",
    "scared": "Change only the facial expression: the {n} looks a little scared and worried, eyebrows raised, wobbly frown.",
    "side": "Turn the {n} to a three-quarter view facing right, happy expression, same pose otherwise.",
    "cheer": "Make the {n} jump happily in the air with a big joyful smile.",
    # CAST4: action poses for travel, bedtime and snack episodes
    "run": "Make the {n} run happily to the right in a lively mid-stride running pose, excited smile.",
    "sit": "Make the {n} sit down calmly on the ground, relaxed and content, gentle smile.",
    "wave": "Make the {n} wave hello with one wing / hand / little arm raised high, cheerful open smile.",
    "point": "Make the {n} point up excitedly at something above, looking up with wide sparkling eyes and an open mouth.",
    "sleep": "Make the {n} fast asleep, curled up cosily, eyes peacefully closed, tiny content smile.",
    "eat": "Make the {n} take a big happy bite of food, cheeks puffed out, eyes closed in delight.",
    # MIDLIFE COMMUTER: M's scenes (commute, office, home)
    "walk": "Make the {n} walk briskly to the right on his way to work, mid-stride, briefcase in his hand, tired but determined face.",
    "sigh": "Make the {n} look worn out and resigned: shoulders slumped, head tilted slightly down, eyes half closed, mouth in a small flat line, no tears, briefcase hanging low.",
    "smile": "Change only the facial expression: the {n} smiles warmly and gently, soft happy eyes, a little moved.",
    "lookup": "Make the {n} raise his chin and gaze up toward the sky with a calm, warm, hopeful smile, relaxed eyebrows, no fear, no sweat, peaceful and moved.",
    "seated": "Make the {n} sit down with the briefcase on his lap and both hands resting on it, as if on a bench, tired gentle face.",
    "back": "Show the {n} from behind, walking away from the camera, briefcase in his right hand, same clothes.",
    "wallet": "Make the {n} look down sadly at an open wallet held in both hands, the briefcase standing at his feet.",
    # MC12 / SH12 winter commute (fresh look: no suit-only scenes this time, a winter overcoat and scarf)
    "coat": "Dress the {n} for a cold winter night: a long dark charcoal wool overcoat buttoned up over his suit and a thick knitted "
            "red scarf around his neck, both hands empty and relaxed at his sides, no briefcase, a calm tired face.",
    "coat_hug": "Dress the {n} in a long dark charcoal wool overcoat buttoned up over his suit and a thick knitted red scarf; he hugs his "
                "own chest with both arms folded over the front of the coat as if keeping something warm inside it, a small warm "
                "secret smile, no briefcase, nothing in his hands.",
    "coat_bags": "Dress the {n} in a long dark charcoal wool overcoat and a thick knitted red scarf; he holds three small white paper "
                 "snack bags together in both hands in front of his chest and looks down at them with a happy little smile, no briefcase.",
    # MC13 / SH13 「괜찮은 척 했나요」
    "bow": "Make the {n} bow politely forward from the waist at about thirty degrees, hands together in front of him, no briefcase, "
           "with a forced polite smile on a tired face.",
    "coat_bench": "Dress the {n} in a long dark charcoal wool overcoat and a thick knitted red scarf; he sits down as if on a bench, "
                  "both hands wrapped around one small coffee can resting on his knees, shoulders slumped, a quiet tired face, no briefcase.",
    # MC14 / SH14 「아버지도 이렇게 버티셨나요」
    "coat_phone": "Dress the {n} in a long dark charcoal wool overcoat and a thick knitted red scarf; he holds a small black phone to his ear "
                  "with one hand, his eyes glistening with held-back tears and a trembling gentle smile, no briefcase.",
    "coat_phone_calm": "Dress the {n} in a long dark charcoal wool overcoat and a thick knitted red scarf; he holds a small black phone to his ear "
                       "with one hand; he keeps his thick black round glasses on; a calm tired face with a small gentle smile, dry eyes, no briefcase.",
    "phone_smile": "Make the {n} hold a small old flip phone to his ear with one hand and smile warmly with crinkled eyes, "
                   "wearing a brown knitted cardigan over a checked shirt.",
    "wipe_tears": "Make the {n} wear a brown knitted cardigan over a checked shirt and gently wipe a tear from his eye with the back of one hand, "
                  "a quiet moved face.",
    "coat_back": "Dress the {n} in a long dark charcoal wool overcoat and a thick knitted red scarf and show him from behind, standing still "
                 "with his head tilted up as if looking up at a tall building, both hands empty at his sides, no briefcase.",
}
# M after leaving the company (songs 2+ of the second-life arc): his own face and hair, everyday clothes, no badge or briefcase
EDITS["office"] = ("Change only her clothes to neat office wear: a light beige blazer over a white blouse, black slacks, low black heels, "
                   "a small black shoulder bag on one shoulder and a company ID badge on a lanyard. Same face, hair and body, standing, "
                   "calm tired-but-kind expression, full body from head to shoes.")
EDITS["home"] = ("Change only his clothes to comfortable everyday home wear: a soft heather-grey knit cardigan over a plain white "
                 "crew-neck t-shirt, loose navy cotton trousers and grey slip-on shoes. Remove the coat, the shirt collar, the tie, "
                 "the ID badge and lanyard, and the briefcase; both hands empty and relaxed at his sides. Same face, glasses, hair and "
                 "body, standing, gentle calm expression, full body from head to shoes.")
EDITS_MH = {
    "walk": "Make the {n} walk calmly to the right, mid-stride, arms swinging loosely, both hands empty, gentle relaxed face.",
    "sigh": "Make the {n} look lost and worn out: shoulders slumped, head tilted slightly down, eyes half closed, mouth in a small flat line, no tears, both hands empty.",
    "smile": "Change only the facial expression: the {n} smiles warmly and gently, soft happy eyes, a little moved.",
    "lookup": "Make the {n} raise his chin and gaze up toward the sky with a calm, warm, hopeful smile, relaxed eyebrows, both hands empty. He keeps his round glasses and the same grey cardigan, white t-shirt and navy trousers.",
    "back": "Show the {n} from behind, standing still and looking ahead, arms relaxed at his sides, same clothes.",
    "bed": ("Show the {n} lying on his side in a single bed under a thick fluffy white blanket pulled up to his chin, only his head on a white "
            "pillow showing above the blanket, eyes open staring blankly, glum tired face. Side view of the whole bed with its wooden frame, "
            "nothing else."),
}
EDITS["cleaner"] = ("Change her into a building cleaning worker at dawn: grey hair tied in a low bun under a small light-blue cloth cap, "
                    "a light-blue work jacket with plain pockets and no logo, dark-navy work trousers, white canvas shoes, cotton work "
                    "gloves tucked in a pocket, no handbag, both hands empty and relaxed. Same kind wrinkled face and glasses, standing, "
                    "gentle sleepy smile, full body from head to shoes.")
EDITS["guard"] = ("Change him into an apartment security guard finishing a night shift: a dark-navy guard uniform jacket and trousers "
                  "with plain shoulder straps and no logo or letters, a navy peaked cap, black shoes; remove the walking cane, both hands "
                  "empty at his sides. Same kind wrinkled face and glasses, standing upright, tired but warm expression, full body from head to shoes.")
EDITS_JUN = {
    "nightshift": "Put a plain dark-green store work vest with no logo and no letters over the {n}'s grey hoodie, same jeans and sneakers, both hands empty, sleepy tired eyes after a night shift, gentle small smile, standing, full body from head to shoes.",
    "walk": "Make the {n} walk calmly to the right, mid-stride, arms swinging loosely, both hands empty, determined gentle face. Same hoodie, jeans and sneakers.",
    "sigh": "Make the {n} look tired and discouraged: shoulders slumped, head tilted slightly down, eyes half closed, small flat mouth, no tears, both hands empty. Same clothes.",
    "phone": "Make the {n} hold a smartphone in his right hand at chest height and look down at its screen with a disappointed, deflated face, no tears. Same clothes.",
    "smile": "Change only the facial expression: the {n} smiles warmly and bravely, soft hopeful eyes. Same clothes.",
    "lookup": "Make the {n} raise his chin and gaze up toward the sky with a calm, determined, hopeful smile, both hands empty. Same hoodie, jeans and sneakers.",
    "back": "Show the {n} from behind, standing still and looking ahead, arms relaxed at his sides, same hoodie, jeans and sneakers.",
}
EDITS_WM = {k: v.replace("hoodie, jeans and sneakers", "blazer, blouse, slacks and shoulder bag").replace("his ", "her ").replace(" he ", " she ")
            for k, v in EDITS_JUN.items()}
EDITS_KID = {"bed": ("Show the {n} sleeping peacefully on her back in a small bed under a thick pastel pink blanket pulled up to her chin, "
                     "eyes closed, calm face, only her head on a white pillow showing above the blanket. Side view of the whole small bed "
                     "with its wooden frame, nothing else.")}
# MC09 payday song: M with his phone, waving his salary goodbye, convenience-store lunch, a big coffee, a piggy bank
EDITS["phone_joy"] = "Make the {n} hold a smartphone in his right hand at chest height and look at its screen with a delighted wide grin and sparkling happy eyes, the briefcase standing at his feet. Same clothes."
EDITS["phone_shock"] = "Make the {n} hold a smartphone in his right hand at chest height and stare at its screen in comic shock: eyes wide open, jaw dropped, eyebrows high. The briefcase standing at his feet. Same clothes."
EDITS["bye"] = "Make the {n} wave goodbye with his right hand raised at shoulder height and a sad, wobbly little smile, the briefcase in his left hand. Same clothes."
EDITS["coffee"] = "Make the {n} hold a very large takeaway coffee cup with a lid in his right hand at chest height, chin up with a proud satisfied little smile, the briefcase in his left hand. Same clothes."
EDITS["kimbap"] = "Make the {n} hold a small triangle rice ball wrapped in seaweed in his right hand and look at it with a resigned but funny smile, the briefcase in his left hand. Same clothes."
EDITS["piggy"] = "Make the {n} hold a small pink piggy bank up in both hands at chest height with a determined serious face, tightly pressed lips. Same clothes."
EDITS_MH["surprised"] = EDITS["surprised"]   # MC08: wakes up, sees the clock
# MC11 weekend dad: fresh looks for the second chorus (user 2026-12-08: a reused place must not repeat the same clothes,
# items and actions - every scene new). One weekend outfit, described the same way in every edit.
WEEKEND = ("a navy zip-up hoodie over a white t-shirt, a grey baseball cap worn forward, grey jogger pants and white sneakers, "
           "same face and glasses")
EDITS_MH["weekend"] = "Change the {n}'s clothes to " + WEEKEND + ". Standing relaxed, both hands empty, cheerful small smile, full body from head to shoes."
EDITS_MH["weekend_tired"] = ("Change the {n}'s clothes to " + WEEKEND + ". Make him exhausted: shoulders drooping, one hand rubbing the back of "
                             "his neck, eyes half closed, a tired crooked smile, full body from head to shoes.")
EDITS_MH["weekend_bags"] = ("Change the {n}'s clothes to " + WEEKEND + ". He carries four bulging paper shopping bags full of groceries, two in "
                            "each hand, arms pulled down by the weight, puffed cheeks, full body from head to shoes.")
EDITS_MH["apron"] = ("Put a plain mustard-yellow kitchen apron with no letters over the {n}'s clothes and yellow rubber gloves on both hands, "
                     "holding a feather duster in his right hand, a resigned funny smile, standing, full body from head to shoes.")
EDITS["stretch"] = ("Make the {n} stretch both arms high above his head with fingers interlaced, eyes closed, a blissful relieved smile, "
                    "standing, no briefcase, empty hands. Same clothes.")
# MC15 「당신도 오늘 많이 힘들었죠」: the wife who waits up for him every night
EDITS_WIFE = {
    "apron_bowl": ("Put a plain light-green kitchen apron with no letters over the {n}'s clothes; she holds one bowl of steaming white rice "
                   "in both hands in front of her chest and smiles warmly but tiredly. Full body from head to shoes."),
    "apron_bowl_calm": ("Put a plain light-green kitchen apron with no letters over the {n}'s clothes; she holds one bowl of steaming white rice "
                        "in both hands in front of her chest; a calm gentle smile, dry eyes, bright soft eyes looking ahead. Full body from head to shoes."),
    "shoulder": ("Put a plain light-green kitchen apron with no letters over the {n}'s clothes; she rubs her tired shoulder with one hand, "
                 "eyes half closed, a weary but gentle face. Full body from head to shoes."),
    "sleep": ("Show the {n} sleeping peacefully on her side in a single bed under a thick cream-coloured blanket pulled up to her shoulders, "
              "eyes closed, calm tired face, one hand resting on top of the blanket, only her head and that hand showing. "
              "Side view of the whole bed with its wooden frame, nothing else."),
}
BAG = "a square black insulated delivery food bag with no letters"
EDITS_RIDER = {
    "bag": f"Make the {{n}} hold {BAG} in both hands at chest height, a bright friendly grin, ready to go. Same clothes and helmet. Full body from head to shoes.",
    "phone": "Make the {n} hold a smartphone in his right hand at chest height and look at its screen with an excited eager grin. Same clothes and helmet. Full body from head to shoes.",
    "stairs": f"Make the {{n}} run up a flight of stairs, one knee raised high, {BAG} in his right hand, a determined face with small sweat drops. Same clothes and helmet. Full body from head to shoes.",
    "breath": f"Make the {{n}} bend forward with both hands on his knees, panting with his mouth open, tired but funny face, {BAG} on the floor by his feet. Same clothes and helmet. Full body from head to shoes.",
    "give": f"Make the {{n}} hold {BAG} out forward with both hands as if handing it over, a warm polite smile. Same clothes and helmet. Full body from head to shoes.",
    "moved": "Make the {n} put his right hand on his chest, eyes gently closed, a relieved happy moved smile. Same clothes and helmet, empty left hand. Full body from head to shoes.",
}
EDITS["bag_happy"] = "Make the {n} hold a brown paper takeaway food bag with no letters in both hands at chest height, a surprised delighted smile. Same clothes. Full body from head to shoes."
EDITS["thank"] = "Make the {n} hold a brown paper takeaway food bag with no letters in both hands and bow a little, a warm grateful smile. Same clothes. Full body from head to shoes."
EDITS_VMOM = {
    "cold": "Make the {n} rub her bare hands together in front of her mouth and blow warm breath on them in the cold, a tired but gentle face, no basket. Same clothes. Full body from head to shoes.",
    "wrap": "Make the {n} hold a small food container wrapped in a cloth bundle in both hands at her chest, a warm shy smile, no basket. Same clothes. Full body from head to shoes.",
    "tired": "Make the {n} stand with slumped shoulders, eyes half closed, a tired worn-out face after a long day, empty hands, no basket. Same clothes. Full body from head to shoes.",
    "smile": "Make the {n} smile warmly with soft crinkled eyes, empty hands together in front of her, no basket. Same clothes. Full body from head to shoes.",
    "tear": "Make the {n} hold out both hands forward gently, a single tear on one cheek, a moved warm smile, no basket. Same clothes. Full body from head to shoes.",
}
EDITS_SON35 = {
    "reach": "Make the {n} reach out both hands forward gently as if to hold someone's hands, a warm tender face with glistening eyes. Same clothes. Full body from head to shoes.",
}
EDITS_BY_CHAR = {"rider": EDITS_RIDER, "vmom": EDITS_VMOM, "son35": EDITS_SON35, "mh": EDITS_MH, "jun": EDITS_JUN, "wm": EDITS_WM, "daughter": EDITS_KID, "wife": EDITS_WIFE}
KEEP = " Keep exactly the same character design, colours, proportions and glossy 3D animated style. Plain light grey background."

def cast_candidates_edit(spec, out_dir):
    os.makedirs(out_dir, exist_ok=True); made = {}
    for char in spec.get("chars", list(BIBLE)):
        base = cutout(char)
        canvas = Image.new("RGB", (1024, 1024), CAST_BG)
        s = 760 / max(base.width, base.height); b = base.resize((int(base.width * s), int(base.height * s)), Image.LANCZOS)
        canvas.paste(b, ((1024 - b.width) // 2, 1024 - 90 - b.height), b)
        init = f"{out_dir}/{char}_init.png"; canvas.save(init)
        ed = EDITS_BY_CHAR.get(char, EDITS)
        pairs = spec.get("pairs")   # [[char, edit], ...] when each character gets its own edit
        for expr in ([e for c, e in pairs if c == char] if pairs else spec.get("exprs", list(ed))):
            for k in range(spec.get("per_item", 2)):
                f, sd, sec = gen_edit(init, ed.get(expr, EDITS.get(expr, "")).format(n=NAMES[char]) + KEEP, prefix=f"E_{char}_{expr}")   # a char-specific table falls back to the shared one
                dst = f"{out_dir}/{char}_{expr}_{k}.png"; shutil.copy(f, dst); made.setdefault(f"{char}_{expr}", []).append(dst)
                log("edit", char, expr, k, sd, f"{sec:.0f}s")
    return made

def cast_candidates(spec, out_dir):
    os.makedirs(out_dir, exist_ok=True); made = {}
    for char in spec.get("chars", list(BIBLE)):
        base = cutout(char)
        canvas = Image.new("RGB", (1024, 1024), CAST_BG)
        s = 760 / max(base.width, base.height); b = base.resize((int(base.width * s), int(base.height * s)), Image.LANCZOS)
        ox, oy = (1024 - b.width) // 2, 1024 - 90 - b.height
        canvas.paste(b, (ox, oy), b)
        init = f"{out_dir}/{char}_init.png"; canvas.save(init)
        fx0, fy0, fx1, fy1 = FACE_BOX[char]
        m = Image.new("L", (1024, 1024), 0)
        ImageDraw.Draw(m).ellipse([ox + b.width * fx0, oy + b.height * fy0, ox + b.width * fx1, oy + b.height * fy1], fill=255)
        from PIL import ImageChops
        m = ImageChops.multiply(m, _alpha_canvas(b, ox, oy)).filter(ImageFilter.GaussianBlur(10))   # face ∩ body, soft edge
        mask = f"{out_dir}/{char}_mask.png"; m.convert("RGB").save(mask)
        for expr in spec.get("exprs", list(EXPRESSIONS)):
            k = 0
            for d in spec.get("denoise", [0.75, 0.88]):
                for _ in range(spec.get("per_denoise", 2)):
                    f, sd = gen_image(f"{BIBLE[char]}, {EXPRESSIONS[expr]}, expressive cartoon face, plain light grey studio background, {STYLE_3D}",
                                      w=1024, h=1024, init=init, mask=mask, denoise=d, prefix=f"C_{char}_{expr}")
                    dst = f"{out_dir}/{char}_{expr}_{k}.png"; shutil.copy(f, dst); made.setdefault(f"{char}_{expr}", []).append(dst)
                    log("cast", char, expr, k, d, sd); k += 1
    return made

# ---------- design: brand-new characters and backgrounds from text (one-time, a person picks) ----------
# spec "design": {"m": {"prompt": "...", "count": 8}}  -> m_0.png ... ; `/pick m=3` makes assets/m_cut.png (the master)
# spec "plates": {"bannerbg": {"prompt": "...", "count": 4, "w": 1344, "h": 768}} -> backgrounds to download (no /pick)
HUMAN_NEG = ", photo, photorealistic, real person, uncanny valley, creepy, distorted face, extra fingers, cropped feet, cut off head"
def design_candidates(spec, out_dir):
    os.makedirs(out_dir, exist_ok=True); made = {}
    for key, d in spec.get("design", {}).items():
        for k in range(d.get("count", 8)):
            f, sd = gen_image(f"{d['prompt']}, full body standing pose, whole body in frame from head to shoes, centered, "
                              f"plain light grey studio background, {STYLE_3D}", neg=NEG_3D + HUMAN_NEG,
                              w=d.get("w", 832), h=d.get("h", 1216), prefix=f"D_{key}")
            dst = f"{out_dir}/{key}_{k}.png"; shutil.copy(f, dst); made.setdefault(key, []).append(dst); log("design", key, k, sd)
    sty = {k: d["stylize"] for k, d in spec.get("design", {}).items() if d.get("stylize")}
    if sty:   # SDXL tends to draw people photo-real: Qwen-Image-Edit turns each candidate into the 3D animated look
        stop_server(); ensure("edit")
        for key, instr in sty.items():
            for dst in made[key]:
                f, sd, sec = gen_edit(dst, instr, prefix=f"S_{key}")
                shutil.copy(f, dst); log("stylize", key, os.path.basename(dst), f"{sec:.0f}s")
        stop_server(); ensure("image")
    for key, d in spec.get("plates", {}).items():
        for k in range(d.get("count", 4)):
            f, sd = gen_image(f"{d['prompt']}, {PLATE_STYLE}", neg=PLATE_NEG, w=d.get("w", 1344), h=d.get("h", 768), prefix=f"B_{key}")
            dst = f"{out_dir}/{key}_{k}.png"; shutil.copy(f, dst); made.setdefault(key, []).append(dst); log("plate", key, k, sd)
    return made

def _alpha_canvas(b, ox, oy):
    a = Image.new("L", (1024, 1024), 0); a.paste(b.split()[-1].point(lambda v: 255 if v > 20 else 0), (ox, oy)); return a

def cast_sheets(made, out_dir):
    from PIL import ImageFont
    by_char = {}
    for key, files in made.items(): by_char.setdefault(key.split("_")[0], []).append((key, files))
    for char, rows in by_char.items():
        tw = 256; cols = max(len(f) for _, f in rows)
        sheet = Image.new("RGB", (tw * cols, (tw + 30) * len(rows)), "white"); d = ImageDraw.Draw(sheet)
        for r, (key, files) in enumerate(rows):
            for c, f in enumerate(files):
                sheet.paste(Image.open(f).resize((tw, tw)), (c * tw, r * (tw + 30)))
                d.text((c * tw + 6, r * (tw + 30) + tw + 6), f"{key}={c}", fill="black")
        sheet.save(f"{out_dir}/sheet_{char}.jpg", quality=88)
