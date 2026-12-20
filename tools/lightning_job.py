"""Run one job (song / cast / episode) on a Lightning AI Studio GPU, the way Kaggle and Modal ran it.
usage: python tools/lightning_job.py SPEC.json OUTDIR
The free plan has no custom images and the service account can't run jobs in someone else's private Studio,
so the service account owns a Studio ("gh-runner"), starts it on a GPU, runs the same kernel.py there, and stops it.
Needs LIGHTNING_API_KEY (service-account key, lit_sa_...). Teamspace: general.
"""
import json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from build_kernel import build_source   # noqa: E402
from lightning_sdk import Machine, Studio, Teamspace   # noqa: E402

H = "/teamspace/studios/this_studio"
MACHINES = {"CPU": Machine.CPU, "T4": Machine.T4, "L4": Machine.L4, "L40S": Machine.L40S, "A100": Machine.A100}


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def pull(st, remote, local, chunk=3 << 20):
    """Download a file through command output: service accounts may not use the file APIs.
    base64 in 3 MB pieces, each checked against its length."""
    import base64
    size = int(st.run(f"stat -c %s {remote}").strip())
    with open(local, "wb") as fh:
        for off in range(0, size, chunk):
            n = min(chunk, size - off)
            for attempt in range(3):
                txt = st.run(f"dd if={remote} bs=1M iflag=skip_bytes,count_bytes skip={off} count={n} status=none | base64 -w0")
                data = base64.b64decode("".join(txt.split()))
                if len(data) == n: break
            else:
                raise RuntimeError(f"short read at {off} of {remote}")
            fh.write(data)
    return size


def main():
    spec_path, out = sys.argv[1], sys.argv[2]
    get_only = spec_path.startswith("GET:")   # fetch the last job's output again (CPU machine), e.g. GET:SH11
    setup_only = spec_path == "SETUP" or get_only   # install tools on a CPU machine first (GPU time is the expensive part)
    spec = {"id": spec_path[4:] if get_only else "SETUP", "lightning_gpu": "CPU"} if setup_only else json.load(open(spec_path, encoding="utf-8"))
    e = spec["id"]
    gpu = spec.get("lightning_gpu", "L40S")
    interruptible = spec.get("lightning_interruptible", not setup_only)
    ts = Teamspace("general")
    st = next((s for s in ts.studios if s.name == "gh-runner"), None) or Studio.create("gh-runner", teamspace=ts)

    # The service account can't upload files to the Studio: the Studio fetches the public repo at this commit itself,
    # builds kernel.py there, and takes earlier shots (retakes) from a release asset the workflow uploaded.
    sha = subprocess.run("git rev-parse HEAD", shell=True, capture_output=True, text=True, cwd=ROOT).stdout.strip()
    repo = os.environ.get("REPO", "voxmac/midlifecommuter")
    rel = os.path.relpath(os.path.abspath(spec_path), ROOT) if not setup_only else ""
    shots_url = os.environ.get("SHOTS_URL", "")
    fetch = (f"df -h {H} | tail -1; rm -rf {H}/job && mkdir -p {H}/job && cd {H}/job && git init -q repo && cd repo && "
             f"git fetch -q --depth 1 https://github.com/{repo} {sha} && git checkout -q -f FETCH_HEAD && "
             f"cp tools/lightning_setup.sh tools/lightning_run.sh .. && ln -s {H}/job/repo/assets {H}/job/assets")
    if not setup_only:
        fetch += (f" && python3 -c \"import json,sys;sys.path.insert(0,'tools');from build_kernel import build_source;"
                  f"open('{H}/job/kernel.py','w').write(build_source(json.load(open('{rel}'))))\"")
    if shots_url:
        fetch += f" && mkdir -p {H}/job/shots && curl -sL {shots_url} -o /tmp/s.tgz && tar xzf /tmp/s.tgz -C {H}/job/shots"

    t0 = time.time()
    try:   # a cancelled earlier run can leave the Studio running (and billing): stop it first
        if "running" in str(st.status).lower():
            log("Studio still running from an earlier run - stopping it first"); st.stop(); time.sleep(20)
    except Exception as ex: log("status check failed:", repr(ex)[:200])
    log(f"starting Studio on {gpu} (interruptible={interruptible})")
    try:
        st.start(MACHINES.get(gpu, gpu), interruptible=interruptible)
    except Exception as ex:
        if not interruptible: raise
        log("interruptible start failed, on-demand:", repr(ex)[:200])
        interruptible = False
        st.start(MACHINES.get(gpu, gpu), interruptible=False)
    t_run = time.time()
    try:
        if get_only: fetch = "true"
        outp = st.run(f"( {fetch} ) 2>&1; echo FETCH_RC=$?")   # run_with_exit_code's stream endpoint is refused
        if "FETCH_RC=0" not in outp: raise RuntimeError("fetch failed: " + outp[:1200] + " ... " + outp[-600:])
        log("job fetched in the Studio:", st.run(f"ls {H}/job; ls {H}/job/shots 2>/dev/null | wc -l").replace(chr(10), " "))
        script = ("echo done > status" if get_only else
                  f"echo running > status; bash lightning_setup.sh > setup.log 2>&1 && echo done > status || echo failed > status"
                  if setup_only else "bash lightning_run.sh")
        st.run_and_detach(f"cd {H}/job && nohup setsid bash -c '{script}' > {H}/job/outer.log 2>&1 &", timeout=5)
        last = ""
        while True:
            time.sleep(60)
            try:
                status = st.run(f"cat {H}/job/status 2>/dev/null").strip()
                tail = st.run(f"tail -c 600 {H}/job/run.log 2>/dev/null || tail -c 600 {H}/job/setup.log 2>/dev/null")
            except Exception as ex:   # an interruptible machine can be taken back
                log("Studio not answering:", repr(ex)[:200]); status = "lost"; tail = ""
                lost = locals().get("lost_n", 0) + 1; lost_n = lost
                if lost >= 8:   # SH14/MC14 2026-12-20: a T4 stopped answering right after the job started and the run
                    raise RuntimeError("Studio stopped answering for 8 minutes (machine taken back or crashed)")   # waited 40 min
                continue
            lost_n = 0
            if tail and tail != last:
                print(tail[-600:], flush=True); last = tail
            if status in ("done", "failed"):
                break
            if status == "lost" and str(st.status).lower().endswith(("stopped", "stopping")):
                raise RuntimeError("the Studio stopped (interruptible machine reclaimed?)")
            if time.time() - t0 > 5.5 * 3600:
                raise RuntimeError("over 5.5 h")
        log("job", status)
        os.makedirs(out, exist_ok=True)
        if status == "done" and (get_only or not setup_only):
            # folder downloads are refused for service accounts; single files are not
            st.run(f"cd {H}/job/out && tar czf {H}/job/out.tgz {e}")
            pull(st, f"{H}/job/out.tgz", "/tmp/out.tgz")
            subprocess.run(f"rm -rf /tmp/xo && mkdir -p /tmp/xo && tar xzf /tmp/out.tgz -C /tmp/xo && cp -r /tmp/xo/{e}/. {out}/", shell=True, check=True)
            log("output:", len(os.listdir(out)), "entries")
        for f in ("run.log", "setup.log", "gpu.txt"):
            try: pull(st, f"{H}/job/{f}", os.path.join(out, f))
            except Exception as ex: log("could not fetch", f, repr(ex)[:120])
    finally:
        mins = (time.time() - t_run) / 60
        try: st.stop()
        except Exception as ex: log("stop failed:", repr(ex)[:200])
        log(f"Studio stopped after {mins:.1f} min on {gpu}{' (interruptible)' if interruptible else ''}")
        os.makedirs(out, exist_ok=True)
        json.dump({"runner": "lightning", "gpu": gpu, "interruptible": interruptible, "minutes": round(mins, 1)},
                  open(os.path.join(out, "lightning.json"), "w"))


if __name__ == "__main__":
    main()
