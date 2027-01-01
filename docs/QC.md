# MIDLIFE COMMUTER 제작 규칙과 자동 검증

SH01(「여섯 시 사십 분」)을 만들며 사람이 직접 찾아낸 문제를 규칙과 자동 검사로 바꿔 둔 문서입니다.
새 노래나 쇼츠를 만들 때는 이 순서대로 검사가 돌아가고, 걸린 것은 사람이 보기 전에 고쳐집니다.

## 1. 노래

| 문제 (SH01에서 실제로 있었던 일) | 규칙 | 자동 검사 |
| --- | --- | --- |
| 60초로 만들어서 마지막 줄이 잘림 | 길이는 가사에 맞춘다 (한 줄 2마디 + 앞뒤 여유) | `song.py`가 생성 전에 길이를 자동으로 늘림 |
| 고른 버전의 끝이 잘림 | 버전을 버리지 말고 끝만 다시 부른다 (`extend`) | 보컬 분리 후 "Song prep" 이슈에 ⚠ 표시 |
| 안 불린 줄 | — | 가사 줄별 일치율 50% 미만이면 ⚠ 표시 |

## 2. 장면 계획 (GPU 쓰기 전, `tools/make_short.py`)

| 문제 | 규칙 |
| --- | --- |
| 이웃 할머니가 장면 중간에 갑자기 나타남 | 동작 설명에 "나타난다/들어온다"를 쓰지 않는다. 등장인물은 첫 화면부터 그려 둔다 |
| 앉은 자세 그림에 벤치가 붙어 지하철 의자 위에 겹침 | `seated` 자세는 쓰지 않는다 (서 있는 자세 사용) |
| 언덕 장면에서 아들이 화면 끝에 잘림 | 인물 위치가 화면 가장자리에 걸리면 실행 전에 막는다 |
| 일본·중국풍 골목 | 장소 설명에 한국/서울이 없으면 "present-day South Korea"를 자동으로 붙인다 |
| 사람 없는 오토바이 | 오토바이·자전거는 되도록 쓰지 않는다 (영상 모델이 탄 사람을 자주 지움). 쓸 때는 반드시 탄 사람까지 쓴다 |

## 3. 그림과 영상 (Modal GPU, `studio/qc.py`)

장면 그림을 그린 직후와 움직임을 만든 직후(첫·중간·끝 화면) 두 번, 이미지 이해 모델(Qwen2.5-VL-7B)이 아래를 확인합니다.

1. 화면이 여러 칸으로 나뉘거나 같은 장면이 겹쳐 있음 (SH01 지하철 1차)
2. 아무도 타지 않은 오토바이·자전거가 움직이거나 길에 있음 (SH01 오르막 30초)
3. 탑·절 같은 일본·중국풍 건물 (SH01 오르막 2차)
4. 주요 인물이 화면에 잘리거나 얼굴·손발이 뭉개짐
5. 만화 캐릭터 옆의 실사 같은 사람
6. 장면 중간에 사람이나 물건이 갑자기 생기거나 사라짐
7. 인물 몸에 붙은 의자·벤치
8. 화면을 크게 차지하는 깨진 글씨

걸리면 장면 그림은 새로 최대 2번, 영상은 1번 더 만듭니다. 그래도 남은 문제는 검토 이슈에 ⚠로 표시되고,
`/retake S4`처럼 그 장면만 다시 만들 수 있습니다. 다 만든 장면은 Modal에 저장되므로 나머지는 다시 만들지 않습니다.

## 4. 자막과 화면

- 가사 한 줄은 끊지 않고 한 줄로 (길면 글씨를 줄여 맞춤), 반투명 띠 위, 화면 아래쪽(높이 83%)
- 상단 시리즈명 없음
- 장면은 가사 한 줄 = 한 장면, 모든 장면에 움직임(Wan 2.2)

## 5. 사람이 하는 일

가사 확정, 노래 버전 고르기(`/approve N`), 등장인물 고르기(`/pick`), 완성본 승인(`/approve`), 고칠 장면 지정(`/retake`).
Claude는 매 결과를 장면마다 처음·중간·끝 화면을 캡처해 직접 확인한 뒤에 보고합니다.

## Learned from SH03 (2026-11-14)
- Costume must match the story: after M leaves the company use `"lead": "mh"` (cardigan; `mh_sigh` is pyjamas for home mornings, `mh_bed` lies under a blanket). Lint blocks `m` (suit, badge, briefcase) in home scenes or in mh songs.
- Review every shot at 0.5 s steps (contact sheet per scene), not 3 frames: stray arms and vehicles appear mid-shot.
- Shot QC now checks 6 frames for vehicles in impossible places (slide, indoors) and hands that belong to nobody; Wan negative prompt lists them.
- Avoid street extras and roads near small children; prefer pedestrian paths, homes and eye-level plates (aerial plates make characters float).

## Learned from SH04 (2026-11-15)
- Every moving scene lists `must` (objects the motion animates: pot, laptop, phone...). The keyframe is checked for them before animating and redrawn if missing; lint refuses a motion that animates something not in `must`.
- `avoid` = scene-specific yes/no questions asked on every shot frame (e.g. steam from the ceiling instead of the pot).
- Plates are drawn square (1024²) and re-drawn at 9:16 from the centre crop: tall SDXL interiors stack into panels.
- An object a lyric depends on (laptop for "이력서를 쓴다") can be a composited `prop` instead of hoping the plate draws it; keep `key_seed` to reuse a good plate.

## Learned from SH05 (2026-11-16)
- Kaggle T4: ~20-30 min per Wan shot. Kaggle runs now use the whole 12 h session; scenes it cannot finish are completed on Modal automatically. Check `pending` in report.json before reviewing.
- Wan invents traffic and passers-by in wide outdoor views and in big windows with a city view (cyclists flying past a window!). For scenes with people, prefer interiors without big city windows; outdoor night paths with buildings attract scooters.
- Every scene with several people: avoid "more people than ..." and "suddenly a different scene"; the Wan prompt now says one continuous shot, nobody else enters.
- Shorts open with the message: songs are asked for a one-bar intro (vocals within 2 s), and make_short trims any intro so the
  first sung line starts 0.6 s in (`skip`; intro-only scenes are dropped, shot ids stay stable). Override with "skip": 0.
- Thumbnails: 5 layouts x 5 fonts x 5 colour sets rotating per Short; the layout avoids the faces of the thumbnail scene; no
  channel-name mark unless thumb.brand is set.

## Opening (user, 2026-11-17)
- No cold open (starting on the hook then jumping back felt awkward). The Short starts on the song's first sung line 1 s in
  (make_short trims the intro so line 1 begins at 1.0 s). The first verse line and the first picture carry the hook.
- Child in bed: the plate must have no bed of its own (the bed comes with the cutout) -> "no bed in the room", avoid "two beds".
- Title card (user, 2026-11-17): the thumbnail title (same font/colours) fades in semi-transparent over the first sung line and fades out (~0.2-4.5 s, upper fifth of the frame). Default for every Short; "title_card": false to turn off.

## Keyframes first, animation second (from SH07, 2026-11-21)
Retakes cost a Kaggle run each (S5 glass, S14 bed, S3 window in SH06). Almost all of them were visible in the keyframe already.
1. `"keys_only": true` in shorts/SHxx.json -> Kaggle draws only plates + keyframes (~15-25 min, no Wan) -> release "SHxx keyframes".
2. Every keyframe is looked at full size: one bed only, no glass/mirrors/fridges, no signs with letters, clothes and place fit the line,
   nobody cut off, people standing where the motion ends (no walking toward furniture/people).
3. A bad one: change the plate words and draw the keys again (cheap). Good ones go to assets/ as `key_SHxx_Sn.png` and the scene
   gets `"key_image": "key_SHxx_Sn.png"` (full file name) - the full run uses them as they are.
4. Full run (`keys_only` false): only Wan. Then the 0.5 s frame review of every shot before delivery.
Lint (make_short.py) now refuses: 'bedroom'/'bed' in a plate when a bed cutout is used; shops without 'no glass'; glass/mirrors in
animated scenes; motions where someone walks toward another person or object.

## Wan prompt words (SH07, 2026-11-23)
Wan runs at cfg 1, so its negative prompt does nothing and every word in the positive prompt pulls. The fixed suffix said
"nobody else enters ... every scooter or bicycle keeps its rider" -> delivery scooters rode through 5 of 15 SH07 shots (even an
office lobby). The suffix now only describes what should be seen, and 'no X' phrases are stripped from the motion text.

## Clocks and endings (SH08, 2026-11-29)
- Wan doubles clock hands when a clock is in an animated shot: a scene with a clock face in view is a still, or the clock is small/out of focus.
- Ending: the song was cut without a fade when it starts later than 0 s (at > 0). edit.py now cuts at what fits after the offset and
  eases out over 2.5 s; outro_sec default 4.5 (last line + ~2 s ringing out + fade).
- bg_lock tuning (SH08 retake): grow is measured by each cutout's HEIGHT (a wide bed cutout swallowed the clock); a running
  character needs lock_grow ~0.35 or the keyframe shows through where the body moved (ghost hair/briefcase);
  freeze_zones [[x0,y0,x1,y1]] force the keyframe (clock faces, signs) even inside a character's area. Check the mask
  (red = keyframe) before spending GPU: tools members_mask() preview.

## Background lock v3: tracked characters, checked plan keys (SH08, 2026-11-29)
- Root cause of the SH08 retake that changed nothing: `lock_grow` and `freeze_zones` were written in shorts/SH08.json
  but make_short.py copied only a fixed list of scene keys, so the renderer never saw them. make_short now **stops on any
  unknown scene key** (PASS_KEYS = sent to the renderer, SCENE_KEYS = used by make_short). Add a new key to one of them.
- A fixed keyframe mask cannot follow a running character (too small = ghost limbs, too big = invented street people
  come through). bg_lock now **tracks the characters per frame**: rembg (isnet) on every frame, keep only shapes that
  continue last frame's characters (new shapes = invented passers-by stay out), plus the characters' keyframe area
  (else the keyframe's copy of them shows as a ghost). `freeze_zones` always show the keyframe. `track: false` = old
  fixed mask. Costs ~3-5 min CPU per shot.
- After a retake, check `episodes/SHxx.json` really carries the fields you changed before dispatching.
- v3 result (SH08-1129-1926): S14 clock fixed (single still hands). S5: tracking worked, but both characters ran out of
  the picture in 3 s and a stranger walked into the spot they left. Fixes: the lint stops running/walking motions that do
  not say "on the spot / stays in the same place" (travel comes from the edit's camera pan); bg_lock measures the tracked
  character area and a shot whose characters shrink below 60 % of the start fails QC and is made again. Tried freezing the
  vacated area from the video: motion blur got frozen as patches - rejected.
- v4 (SH08-1129-2037): characters stayed in the picture (on-the-spot running works). Left: where a character stood in the
  keyframe but not in a later frame (the runner's head bobbing down) the video's background showed - a tree trunk
  flickering above his head. Fix: `make_clean_plate` paints the characters out of the keyframe with masked SDXL (only
  their area; checked with the tracker that no character is left) and bg_lock shows that clean plate there. If the
  repaint still contains a character, the video is used there as before (logged).
- v5 (SH08-1129-2234): trunk gone, but the SDXL masked repaint filled the hole with haze - a blurry halo above the head.
  Clean plate now from Qwen-Image-Edit ("remove the people, keep everything else") colour-matched to the keyframe; SDXL
  only as fallback. S7: the bus drove away backwards (its windscreen faces left, Wan moved it right). Vehicle motions
  must name the direction from the keyframe ("drives forward to the left, front first") - lint enforces it - and the
  road strip is a `move_zones` band so bg_lock lets the bus move.

## Upbeat songs and voice height (MC09, 2026-11-30)
- Upbeat words in the style ("cheerfully", "energetic", "catchy") push ACE-Step's male voice up: MC09's first take sang
  38-47% above F#4 in all 4 seeds (ballads ~12%, MC08 pick 23%). Give the energy to the band, keep the voice "relaxed
  laid-back crooner, melody stays low, half-spoken verses", and use a low key (A major / C major). Aim high_share < 0.25.

## Song order (user rule, 2026-11-30)
- Never two upbeat songs in a row: alternate so the 70/30 mix is spread out (e.g. U B U U B U U B ... with no U U back
  to back means roughly U B U B with a ballad at least every other song). MC08 upbeat, MC09 upbeat -> MC10 is a ballad.
- Fill the whole Short with singing: lyrics run to the end (verse, chorus, bridge, chorus, outro) - no 20-30 s
  instrumental tail. If a take stops singing early, repaint the tail with the added sections.
- Repaint windows (MC09): give the repaint only the lines that belong in its window (`extend.lyrics`), ~4 s per line at
  120 BPM, and keep windows short (<= ~30 s, <= 6-7 lines). With the whole lyric sheet and a 46 s window all 4 takes
  lost their place (sang the verse again, skipped lines, left 14 s gaps). Several fixes = several short passes.
- Repaint cannot add a new sung section where the source take is instrumental (MC09 0352: 39-66 s stayed almost
  instrumental). The song must be written full length from the start: ~16 lines for a 60 s Short at 110-125 BPM
  (verse 4, chorus 4, bridge 2, chorus 4, outro 2); 10 lines get sung in ~38 s and leave a long instrumental tail.

## SH09 first render (Modal, 2026-12-01)
- S5/S9: Wan walked the man up to the camera until his face filled the frame (no "stay" words). wan_prompt now always
  adds "they stay where they stand in the picture, everything they hold stays in their hands", and bg_lock fails a shot
  whose tracked character area grows past 150 % (remake).
- S14: "takes a sip" -> he lowered the big cup fast; the tracker's 2x growth cap cut the cup off and the clean plate
  showed through (cup vanished, a smear). Cap now 3x with a 4 % reach; motion keeps props up ("holds ... the whole time").
- S4: "pat his back" pulled the coworkers into M and off the edge - keep touches out of multi-person motions.
- SH09 retake 2: S14 Wan added a second "coffee man" stepping in beside M; with the wider 3x reach the tracker took him
  in as part of M. Tracker now refuses a frame whose new pixels beyond the small reach exceed 20 % of the character
  (only small moves are followed); the 150 % area check fails gradual walk-ins. S9 also pushed in (area growth) - retaken.
- SH09 retake 3: on Modal T4 the visual QC is off, so a measured bg_lock problem (S9: three clones, area 314 %) did
  not trigger a remake. Now any bg_lock problem is remade right away (up to 2 more takes, new seed) without the
  checker; if it still fails, report.json marks the shot "problem". Also seen: the Qwen clean plate is often rejected
  by the strict tracker check ("still shows a character") -> video used there; to investigate.
- SH09 S9: Wan turned a centred, front-facing man holding an object at his chest into THREE identical men on 3 of 3
  seeds (stock-photo pose). bg_lock cannot repair that (ghost clones). Keyframes: avoid the dead-centre symmetric
  front pose for a single character - place him off-centre, smaller, with the room around him.
- bg_lock guards added: tracked shapes are bounded to `lock_reach` (0.15 of each character's height) around the
  keyframe shape, and the masks are unioned with the neighbouring frames (a cup missed for one frame no longer
  flashes away, SH09 S14).
- SH09 S9 again (off-centre key): Wan still grew faint copies of the man holding the piggy bank beside him (ghosts
  after the reach bound). A single character holding an object at his chest is the trigger (S10 with wife + son never
  cloned). Fix: a second character in the shot (daughter looking up at him).
- SH09 S14: Wan wrote fake text on the big plain cup while it was held still. A prop the motion keeps still is a
  freeze zone like a clock face ([0.21,0.40,0.51,0.62] = the cup above the hand); the wording says "plain white cup".
- SH09 S14 freeze zone on a hand-held cup = double cup (the hand still moves). Freeze zones only for things nobody
  holds (clocks, signs on walls). Instead S14 reuses the clean take's seed (video_seed 1626720579 from SH09-1201-0732):
  same Wan output, and its one-frame cup flash is gone with the temporal mask union.
- SH09 S9 with the girl: M stepped to the centre and the girl walked out, the total area stayed the same so nothing
  failed. bg_lock now checks every character on its own (each must keep 50-160 % of its start area inside its own
  reach zone).

## See-through hands and arms (user report SH09 S3, 2026-12-01)
- Cause: bg_lock keeps the approved background everywhere except the tracked characters. rembg (the cut-out model)
  misses motion-blurred hands and thin limbs; there the background - and since the Qwen clean plate, an EMPTY
  background - was laid over the hand, so it looked half transparent. Shots with big arm moves (waving, raising a
  phone/cup) were hit; shots with small moves looked clean.
- Fix: near each character (8 % of the frame height around the tracked shape, inside the reach zone) every pixel that
  differs from the background plate is treated as character. A moving hand is never painted over again.
- The untouched Wan output is now kept as <shot>_raw.mp4, so bg_lock can be redone without GPU time.
- Review: check hands/arms on every frame of moving shots, not 6 frames per shot (the S3 ghost hand was missed).
- SH09 full re-render on Modal T4 was killed by the function's 4 h timeout and every finished shot was lost (shots were
  copied to the volume only at the end). Now: each finished shot is copied to the volume right away and the volume is
  committed every 2 min; timeout 10 h; long re-renders use L40S (3-4x faster, visual QC on, similar total cost).
- The per-character check used mask area: raising an arm with a phone doubled it and honest shots failed 3 times.
  Now it compares each character's height (walking up to the camera), position (walking away) and only a big area loss.
- SH09 L40S re-render: S3, S6, S12 (all M alone) grew a crowd of suited clones. Cause found: the wan_prompt suffix
  added 2026-12-01 said "only these characters move and they stay where they stand" - plural words for ONE man pull
  more men in (S9's clones started with the same suffix). wan_prompt now states the count: "only one person is in
  the picture the whole time ... he stays where he stands" / "only these two people ...".
- The see-through fix (pixels near a character that differ from the background stay video) let those clones in
  beside M. Now only changed regions attached to the tracked character count (a hand, a cup), not a separate body.

## Background moving / blurring with the characters (user report SH09, 2026-12-02) — must never happen again
Symptom: around a moving character the background looked see-through or smeared and moved along with him.
Causes (all in bg_lock's matte, found with a per-pixel motion map of the locked shot — background should be black):
1. The matte was the tracked body grown by 2.5% of the height (MaxFilter) and blurred: a ~20 px band of *video* background
   around every character. Wan redraws that background each frame, so the band wobbled and blurred with him.
2. "Anything within 8% of the height that differs from the plate is the character" (added for the see-through hand) took in
   whole blocks of background Wan redrew next to the body (SH09 S9: window blinds behind M's head; S3: chair legs).
3. The clean plate was usually refused (the cut-out model ran on it and saw furniture as "a person"), so the keyframe area
   came from the video.
Fix (v4):
- Matte = the cut-out's own soft alpha (rim pixels with alpha > 30 attached to the body), solid inside, 1.5 px feather.
  No grown band anywhere.
- Tracker: frame 0 starts from the approved keyframe cut-out (held props included), and each frame also carries the
  previous frame's shape along with optical flow (a phone against the background, a blurred hand stay solid).
- "Differs from the plate" counts only inside the keyframe silhouette grown by 1% and only when attached to the body.
- Clean plate accepted when > 60% of the characters' area changed vs the keyframe (people really painted out).
Check before any paid render: `relock.yml` (free CPU runner) redoes bg_lock on saved raw shots (`/shots/<id>_<shot>_raw.mp4`
on the Modal volume) and publishes raw | old | new sheets + the inputs. Look at a motion map (mean |frame diff|): nothing
may move outside the characters' outline.

## Ballad length and sung-word checks (MC10, 2026-12-02)
- fit_seconds gives every line two bars: 16 lines at 78 BPM = 117 s. Ballads: lines = (seconds / bar - 6) / 2 -> ~10 lines
  at 82 BPM for a ~75 s song. The 16-line rule is for upbeat songs at 120+ BPM.
- User rule: sung words must always match the lyrics. Every song run now posts the line-by-line Whisper check (medium and
  large-v3 on demucs vocals) on its review issue automatically (publish.sh -> asrcheck). Offer only takes where both models
  hear every line; name any word that is still doubtful.
- Words the model kept mis-singing in every take: 계단 세 층 (-> 세 점), 전날 (-> 첫날). Rewrite such words (삼 층 계단,
  어젯밤부터) instead of repainting.
- Repainting single lines inside a sung passage failed (0355, all 4 garbled): Whisper large-v3 segment starts were 1.5-2.5 s
  early, so the window cut a line in half. New full takes with the corrected lyrics (8 seeds, ~$0.08 on T4) are cheaper
  and safer than repaint passes.

## SH10 (2026-12-02): street painted into indoor clean plates; cost lessons
- The Qwen clean-plate prompt said "the same street, buildings, trees and light" (written for SH08). Indoors it painted a
  tree-lined street where the people stood (S1 hospital, S2 kitchen, S12 hall); the new difference test accepted it
  (it had changed a lot), and grey/street patches showed around the characters. Now the prompt names the place from the
  plan; plates are versioned (v2) in the cache. Numeric "fits its surroundings" tests did not separate good from bad plates
  (row-band colour distance: bad 22-64, good 13-56) - so plates are LOOKED AT before the paid animation:
  `keys_only: true` + `make_plates: true` makes the approved keyframes' plates on a T4 (~5 min each) and publishes them
  next to the keys (keys/Sx_clean.png).
- Wan cfg 1: "stares at the cup of water" made him pick it up and drink (lyric: he holds off). Do not name an object the
  character must NOT touch.
- Modal costs: a T4 Wan shot took 21.5 min + 7.5 min tracking; L40S 1-1.5 min. The tracking ran on Modal's default
  0.125-core share: cpu=8 cut it to ~1.5 min. Animate on L40S with 8 cores, QC off; plates on T4.
- Shots are saved per shot with their raw take, so a cancelled run never loses the raw for relock.

## Held things and stretched hands cut off (user, SH10 39 s / 58 s, 2026-12-03)
- The cut-out model gives a held plate or a stretched hand only half alpha (60-150); the tracked mask kept a > 100 and the
  lock reach ended at 15% around the keyframe silhouette, so the plate was laid over the salad plates and both hands.
  Fix: lock_reach 0.3 by default; pieces with a > 60 touching the body (within 3x the near distance) are shown solid.
- S9's plates were invented by Wan ("blinks at the plates of vegetables" -> plates flew into his hands): retaken without
  naming them. Again: name in the motion only what the character really does.
- relock.yml can now write relocked shots back to the volume (put=yes), so a compositing fix needs no GPU re-render;
  relock.py clears a stale plate per episode (a SH09 plate was once laid under SH10 S9 in a local test).

## Fixing one mis-sung line of a picked take (MC11, 2026-12-03)
- User picks a take for its sound; fix only the wrong words, keep the rest bit-identical (check: correlation 1.0 outside
  the window).
- Window edges from the separated vocals' energy (prep -> vocals.wav), never from Whisper segment starts.
- A window at the very start of the song needs the FULL lyric sheet: with only the line (0759) or two lines (0817) all 8
  takes were garbled ('아 아 아', English). With the full sheet (0844) 3 of 4 takes sang the line right.

## User rules 2026-12-08 (SH11 review)
- Sound: MC11 sounded muffled next to earlier songs. Measured: +1.5 dB boxy 0.8-2.5 kHz, -1.5 dB presence, -3 dB air vs
  MC08/MC09. edit.finalize now tone-matches every song to the channel's clean mixes (TONE_TARGET, +/-4 dB per band) before
  loudnorm.
- Never repeat: a reused place in a second chorus must get new clothes, items, actions and composition; never bring back
  an item that defined an earlier Short (SH09's big coffee showed up again in SH11). Make new cast looks (CAST18 weekend
  outfit, apron) instead of re-animating the same keyframe.
- Swings: Wan swings the chains/seats; bg_lock keeps the plate, so seat pieces near the characters popped in and out
  ("겹치거나 사라지는", red flecks). Keep the swing set away from the characters and freeze it (freeze_zones).

## bg_lock v6: SAM 2 video segmentation (user 2026-12-09: "the outline of every moving character is still blurred")
Causes found by zooming SH11 at full size:
1. The cut-out model (rembg) joins things touching a person - a slide, a sofa arm, a shelf - into one shape; the old tracker
   kept every shape touching the character, so that background came from the video: soft, drifting, with a hard seam
   where it met the plate or a freeze zone.
2. The masks were united with the neighbouring frames: the video showed where an arm had been a frame earlier.
3. Compositing ran at the video's 480x832 with 4x-downscaled masks: soft background everywhere, stair-step edges.
4. A thin "flow + cut-out band" tracker (tried) lost fast arms entirely; a "differs from the plate" gate punched holes where
   skin matched a yellow slide.
Fix: SAM 2 (facebook/sam2.1-hiera-small) follows each character from the keyframe silhouette as its own object; its soft
mask is the matte (rim < 22% pulled in). No neighbour union. Composite at the keyframe's 768x1344 (background exactly as
approved, characters upscaled). Freeze zones only apply with the old tracker (with SAM 2 the plate is already static and a
freeze zone cut an ear). Old rembg tracker stays as the fallback. Relock (free CPU) runs SAM 2 at ~3-10 min a shot.
Also: a cast edit with "puffed cheeks / pulled down by the weight" made M chubby in both takes (SH11 S12) - describe the
action, not effort words that change the body.

## Kaggle queue stuck 2 days (SH11 S12, 2026-12-11)
- Cause: "Maximum batch GPU session count of 2 reached". Each queued version of a notebook holds one of the 2 batch GPU sessions;
  re-pushing midlife-sh11 (T4 v7, then P100 v8) left two queued versions, so nothing could ever start even with quota left.
- Fix: `kdelete.yml` deletes a stuck notebook; `kaggle_suffix` in the plan pushes under a new name (state/slug/<id> tells collect).
  Never re-push a queued notebook: delete it first, then push under a new name.
- produce.yml fell through to Modal when Kaggle refused the push, even with state/no_modal (about 10 min of T4 spent and lost).
  Now a refusal opens a "Kaggle refused" issue and Modal is never used unless runner=modal is asked for.

## SH11 S11/S12 on Lightning (2026-12-14)
- S12 "walks briskly on the spot ... puffs out his cheeks": Wan walked him at the camera into a giant close-up, and the
  cheeks made his face round for the whole shot. Lint now refuses a front-facing walker "on the spot" and "puffs out cheeks".
- S11 "dusts quickly from side to side with the feather duster": the duster smeared into a motion-blur ghost.
  Lint now refuses fast-swung props (duster, broom, racket...): swing slowly or hold still.
- Runner: Kaggle's free GPU queue stopped (Dec 2026, queue 1800-2300+). Lightning AI (lrun.yml): service-account Studio
  gh-runner, L40S interruptible; the Studio fetches the repo itself and files come back through command output
  (service accounts may not use Lightning's file APIs). Keys+plates 6 min, one shot + assembly 27 min.

## bg_lock v7 + plates v3 (2026-12-14, user: "still blurred / translucent between character and background")
- Translucent moving limbs: the SAM 2 soft alpha was used as the blend weight; SAM gives 0.3-0.7 on motion-blurred hands,
  so a waving hand let the plate show through (SH11 S12 bag through his hand). v7: one opaque cut at SAM 0.3, holes filled,
  only the 1-2 px upscale edge. Tried and dropped: adding pieces near the body that differ from the plate (they stuck
  background seams to him).
- Seams next to characters: the clean plate was the keyframe outside the silhouette + Qwen's repaint inside, cut exactly at
  the silhouette; Qwen redraws nearby things a little moved (S7 slide), so a broken edge showed whenever he moved.
  Plates v3: every repainted piece that differs from the keyframe and touches the silhouette comes in whole (within 12% of
  the height), so the cut runs where both pictures agree. The raw repaint is kept as *_repaint.png. Cache tag v3.

## bg_lock v8 matte (SH12, 2026-12-14)
- Cause of the grey patch beside M's head (S15) and the ragged blue blotches round the legs (S16): SAM 2's soft mask is
  coarse - background next to and between the people sits at alpha 0.4-0.6. Cut at 0.3/0.4 (v7/v7.1) it took that
  background from the VIDEO, which shows the keyframe's background, while the clean plate (a repaint) shows something
  else there (a cabinet, white snow). Every such piece showed as a patch that moved with the person.
- v7.2 (drop rim pixels that look like the keyframe, outside the key silhouette) did not help: most of the band lies
  inside the keyframe silhouette.
- v8 `hysteresis_matte`: sure core alpha > 0.85; the 0.68-0.85 band joins only where the frame looks like neither the
  video background estimate (keyframe with the people inpainted) nor the clean plate; only pieces connected to the core;
  small holes filled; still solid. `matte_v7: true` on a shot falls back.
- Relock dumps mattes with BGLOCK_DUMP (relock.yml): SAM alpha | solid matte | final | outside-key mask.

## GPU roles (decided 2026-12-26)
- Kaggle: songs, CAST cutouts, keyframes/plates only. Video animation (Wan) on Kaggle stays QUEUED forever (SH15 2026-12-23..26, also earlier) -> never send animation to Kaggle.
- Lightning: video animation only, when monthly credits return.
- SH15: all 16 keys + plates picked (assets/key_SH15_S*.png); next step = animate on Lightning (keys_only false, already set; drop kaggle_suffix).
- 2027-01-01: Modal credits refilled. Split: Kaggle (auto, state/no_modal kept) = songs, CAST, keys/plates; Modal L40S (runner=modal, by hand) = Wan animation and retakes.

## Cast direction (user, 2027-01-01) - from SH16 on
- Not M-centred. Each Short: a varied cast across ages (student, young adult, middle-aged, elderly) and jobs
  (e.g. nurse, delivery rider, cook, teacher, construction worker, taxi driver, office worker, shop owner, farmer, cleaner).
- Outfits and places must vary per scene and fit each person's job/age; no repeated suit-and-briefcase look.
- M may appear, but as one of many; new characters need new CAST runs on Kaggle (cheap) before keys.
- Song themes too (user, 2027-01-01): each song is about a different person/job/age (a student before exams, a young job seeker,
  a night-shift nurse, a delivery rider in the rain, a retiring father, a grandmother at the market...), not always the
  middle-aged office dad. Lyrics, characters and places all follow that song's person. Keep ballad 7 : upbeat 3.
- bg_lock v9 (2027-01-01): inside the keyframe silhouette, pixels differing from the clean plate stay solid (fixed see-through
  legs/briefcase, SH15 S4/S10/S15). Side effect: Wan's breath puff next to a face is kept too (SH15 S12) -> such shots use
  "matte_v8": true. Check for grey puffs beside faces after v9.
- SH15 S11 (2027-01-01): Wan invented a man walking in with a teacup beside the sleeping wife (empty space at the right of the
  frame); bg_lock hid most of him but left see-through legs and ate half the blanket. Fix = re-render with "alone in the quiet
  room ... everything else stays completely still" + new video_seed. Check raw Wan (relock sheet) when a ghost appears.
- wan_prompt (2027-01-01): a lone woman was described as 'he ... his hands' -> Wan added a man (SH15 S11 twice). Now she/her via FEMALE_CHARS; add new female characters there.
