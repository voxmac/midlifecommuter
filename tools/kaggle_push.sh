#!/usr/bin/env bash
# Start a job on Kaggle (free T4). usage: kaggle_push.sh ID SPEC.json  -> exit 0 = running (state/pending/ID), 1 = not started
e=$1; f=$2; U=$KAGGLE_USERNAME
if ! command -v kaggle >/dev/null; then pip install -q kaggle six >/dev/null; fi
if [ ! -f ~/.kaggle/kaggle.json ] && [ ! -f ~/.kaggle/access_token ]; then
  mkdir -p ~/.kaggle
  KAGGLE_KEY=$(printf '%s' "$KAGGLE_KEY" | tr -d "[:space:]\"'"); export KAGGLE_KEY
  if echo "$KAGGLE_KEY" | grep -Eq '^[0-9a-f]{32}$'; then printf '{"username":"%s","key":"%s"}' "$U" "$KAGGLE_KEY" > ~/.kaggle/kaggle.json
  else printf '%s' "$KAGGLE_KEY" > ~/.kaggle/access_token; export KAGGLE_API_TOKEN=$KAGGLE_KEY; fi
  chmod 600 ~/.kaggle/*
fi
kaggle datasets list --mine > /dev/null || { echo "::warning::Kaggle auth failed"; exit 1; }
# assets dataset (characters, songs, fonts): new version only when the files changed
if [ ! -f /tmp/assets_synced ]; then
  echo "{\"title\": \"midlife-assets\", \"id\": \"$U/midlife-assets\", \"licenses\": [{\"name\": \"other\"}]}" > assets/dataset-metadata.json
  H=$(cd assets && ls | grep -v dataset-metadata | xargs sha1sum | sha1sum | cut -c1-12)
  if kaggle datasets status $U/midlife-assets >/dev/null 2>&1; then
    if [ "$H" != "$(cat state/assets_hash 2>/dev/null)" ]; then
      NEWEST=$(cd assets && ls -t | grep -v dataset-metadata | head -1)
      kaggle datasets version -p assets -m "sync $H" -q --dir-mode zip
      # 'status: ready' is the OLD version until the new one is registered: wait until the newest file is in the dataset
      # (MC08 pass 2 started on the old version and could not find its source take)
      for i in $(seq 1 40); do sleep 30; kaggle datasets files $U/midlife-assets --page-size 500 2>/dev/null | grep -q "$NEWEST" && break; echo "assets: waiting for $NEWEST"; done
    fi
  else kaggle datasets create -p assets -q --dir-mode zip; fi
  rm -f assets/dataset-metadata.json; mkdir -p state && echo "$H" > state/assets_hash
  for i in $(seq 1 40); do st=$(kaggle datasets status $U/midlife-assets 2>/dev/null | tr 'A-Z' 'a-z'); echo "assets: $st"; case "$st" in *ready*) break;; esac; sleep 30; done
  touch /tmp/assets_synced
fi
SHOTS=""
if python -c "import json,sys;s=json.load(open('$f'));sys.exit(0 if s.get('shots') and s.get('retake') else 1)"; then
  # a retake: the other scenes' finished shots come from the Modal volume (no GPU used) into the Kaggle dataset midlife-shots,
  # so Kaggle only renders the retaken scenes
  pip install -q modal >/dev/null
  rm -rf /tmp/shots && mkdir -p /tmp/shots
  for n in $(modal volume ls midlife-commuter-cache /shots 2>/dev/null | grep -o "${e}_S[0-9]*\.mp4" | sort -u); do
    modal volume get midlife-commuter-cache "/shots/$n" /tmp/shots/ >/dev/null 2>&1 || echo "could not fetch $n"; done
  echo "previous shots: $(ls /tmp/shots | wc -l)"
  if ls /tmp/shots/*.mp4 >/dev/null 2>&1; then
    echo "{\"title\": \"midlife-shots\", \"id\": \"$U/midlife-shots\", \"licenses\": [{\"name\": \"other\"}]}" > /tmp/shots/dataset-metadata.json
    if kaggle datasets status $U/midlife-shots >/dev/null 2>&1; then kaggle datasets version -p /tmp/shots -m "$e shots" -q
    else kaggle datasets create -p /tmp/shots -q; fi
    for i in $(seq 1 40); do st=$(kaggle datasets status $U/midlife-shots 2>/dev/null | tr 'A-Z' 'a-z'); echo "shots: $st"; case "$st" in *ready*) break;; esac; sleep 30; done
    SHOTS="--shots-dataset"
  fi
fi
d=$(KERNEL_PREFIX=midlife KERNEL_DATASET=midlife-assets python tools/build_kernel.py $f $U $SHOTS) || exit 1
out=$(kaggle kernels push -p "$d" --accelerator "$(python -c "import json;print(json.load(open('$f')).get('kaggle_accel','NvidiaTeslaT4'))")" 2>&1); echo "$out"
echo "$out" | grep -qi "successfully pushed" || { echo "::warning::Kaggle did not take $e (quota or busy) -> Modal"; exit 1; }
mkdir -p state/pending && date -u +%FT%TZ > state/pending/$e
# a kernel stuck in the queue can be left behind under a new name (kaggle_suffix): collect reads the slug from here
sfx=$(python -c "import json;print(json.load(open('$f')).get('kaggle_suffix',''))"); mkdir -p state/slug
if [ -n "$sfx" ]; then echo "midlife-$(echo $e | tr 'A-Z' 'a-z')$sfx" > state/slug/$e; else rm -f state/slug/$e; fi
