# Beatify Automix Analysis Server (free)

Server-side automix **analysis** for Beatify. Mixing stays on the phone;
this server only returns a small JSON (beats, downbeats, BPM, sections,
key/Camelot, loudness, energy, vocal activity, mix-in/mix-out cues).
Designed to cost **Rs 0**: free models, free hosting, no API keys.

## Why this stack
- **Beat This! final0** (MIT, CPJKU, ISMIR 2024) ONNX for beat/downbeat —
  state-of-the-art free model, commercial-safe license. Downloaded at
  Docker build with pinned SHA-256, never committed to git.
- Sections: classical novelty segmentation (no model, no license risk).
  All-In-One (MIT) needs Demucs stems and is heavy on free CPU; SongFormer
  weights are CC-BY-NC and Essentia/madmom weights are non-commercial —
  all deliberately excluded.
- Vocal activity: band-energy heuristic, labelled as such in output.
- Key: chroma + Krumhansl-Kessler, with Camelot code for harmonic mixing.
- Framework: Python stdlib HTTP + numpy + onnxruntime. No FastAPI —
  free tiers have tight RAM and this needs none of it.
- Graceful degradation: no model / inference failure -> classical
  onset+DP tracker with lower `confidence`, never a 500 on valid audio.

## Legal design (important)
**Upload-only.** This server never downloads from YouTube or any streaming
service. The app uploads audio it already lawfully has (downloaded/local
files), or asks `GET /analysis/{track_id}` for a cached result. Raw audio
is deleted immediately after analysis; only the analysis JSON is cached
(SQLite, keyed by track_id + audio SHA-256). Rate limit + size/duration
caps are built in.

## API
- `GET /health` -> `{ok, schema, beat_this_model, cost}`
- `GET /analysis/{track_id}` -> cached analysis or 404 `not_cached`
- `POST /analyze` -> multipart form (`audio` file + `track_id`) or raw
  audio body with `?track_id=`. Returns analysis JSON (`cached: true/false`).

Response: client contract v1 (`version: 1`, see docs/automix-server-client.md) plus server extras (`schema: beatify-automix/1`), typically <50 KB:
`duration_s, bpm, beats[], downbeats[],
sections[{start,end,label,confidence,mean_energy}] (labels
intro/verse/chorus/bridge/outro, boundaries snapped to downbeats),
phrases[{time,bars_from_start,strength}] (8/16-bar),
cue_candidates[{time,kind,confidence,reason}], structure_method,
key{key,mode,camelot,confidence}, loudness_dbfs_rms, energy_per_s[],
vocal_activity_per_s[], cues{mix_in,mix_out,phrase_bars,first_downbeat,
last_downbeat}, method, confidence, audio_sha256, cached`

Env: `PORT` (7860), `MAX_UPLOAD_MB` (30), `MAX_DURATION_S` (900),
`RATE_PER_MIN` (20), `CACHE_DB`, `MODEL_VARIANT` (`q8` default / `fp32`), `BEAT_THIS_MODEL` (explicit path override).

## Run locally
```
pip install -r requirements.txt   # numpy + onnxruntime; ffmpeg required
sh fetch_model.sh                 # q8 model, 23 MB (default)
MODEL_VARIANT=fp32 sh fetch_model.sh  # full precision, 83 MB (Oracle/phone)
python app.py                     # :7860
python tests/test_server.py
```

## Free deploy options (Rs 0, in order)

Checked 2026-12-27 against official pages. Free tiers change without
notice — re-check before deploying.

### 1. Oracle Cloud Always Free (primary, card for verification)
Ampere A1: **2 OCPU / 12 GB RAM** total (halved from 4/24 in June 2026 —
ignore tutorials quoting 4/24), 200 GB block storage, no PaaS sleep.
Card required for identity verification (temporary hold, no charge;
prepaid/virtual cards rejected). Home region is **locked forever** and
Always Free compute must live there. "Out of host capacity" retries can
take days. Idle instances (7 days of CPU/network/memory all <20%) may
be reclaimed — keep an off-Oracle backup + redeploy script.

Steps:
1. Sign up for Oracle Cloud Free Tier; choose home region deliberately
   (cannot be changed). Expect a temporary card verification hold.
2. Compute -> Instances -> Create: shape `VM.Standard.A1.Flex`,
   **2 OCPU / 12 GB (never exceed)**, Ubuntu aarch64 image, boot volume
   47 GB, public subnet with public IPv4, add your SSH key. Retry
   across availability domains/days if capacity errors appear.
3. Open the port in **two** places: VCN security-list ingress rule and
   the Ubuntu host firewall (Oracle images block non-SSH ports).
   Restrict SSH (22) to your own IP.
4. SSH in, install Docker, clone repo, build **on the VM** (native
   arm64): `docker build -t automix-server automix-server/`, run with
   `--restart unless-stopped -e CACHE_DB=/app/cache.db` (persistent
   cache) behind a TLS reverse proxy (e.g. Caddy) on 443. The app
   needs an https URL.
5. Before day 30, delete any trial-created non-Always-Free resources.
   **Never upgrade to Pay As You Go** (irreversible). Log in monthly
   (30-day abandonment rule).

### 2. Render free (no-card fallback)
512 MB RAM / 0.1 CPU, spins down after 15 idle minutes (~1 min wake),
750 free instance-hours/month, ephemeral disk. Default model is q8
(23 MB int8, `MODEL_VARIANT=q8`): live fp32 test 2026-12-27 gave a 502
then 40 s for a 16 s click — a real song would blow the client's 45 s
upload timeout. q8 + 750-frame chunks + cached session: local synthetic
180 s song 6.6 s, peak RSS 375 MB, exact 120 BPM. Render 0.1 CPU will
be slower than local; first song after wake is the slow one, cache and
prefetch cover the rest. fp32 (`MODEL_VARIANT=fp32`) is for
Oracle/phone only.

Steps:
1. Sign up (GitHub login works). **Add no payment method, ever** —
   without one, exhausted limits suspend the service instead of billing.
2. New -> Web Service -> connect repo, runtime Docker, root directory
   `automix-server`, region Singapore, instance type Free.
3. Nothing to configure for port: Render injects `$PORT`, the app binds
   it. Set health-check path `/health` (answers immediately; model
   loads lazily on first analysis).
4. Test with your longest song first: RAM, inference time, cold start.
   Client must tolerate a slow first response after idle (it falls
   back to on-phone analysis on timeout).

### Ruled out / watch out
- **Hugging Face Spaces:** CPU Basic hardware is free (2 vCPU/16 GB)
  but creating a Docker/Gradio Space now requires a paid PRO plan for
  new accounts. Not Rs 0 anymore. (If you already have PRO or a
  grandfathered Space, port 7860 already matches.)
- **Koyeb:** new sign-ups must take Pro at $29/month. Not Rs 0.
- **Fly.io:** $5/month allowance with a card; one always-on 512 MB
  Machine fits, but exceeding $5 bills the **whole month** from the
  first cent and there is no spending cap. `fly deploy --ha=false`
  (default creates 2 Machines). Only with eyes open.

### Avoiding accidental billing — checklist
- Oracle: never PAYG; A1 total <= 2 OCPU/12 GB; delete trial
  resources before day 30; one account only.
- Render: no payment method added — overages suspend, never bill.
- Fly: low spend alert, check billing weekly, `--ha=false`, small
  JSON responses only.
- HF/Koyeb: don't start a paid plan expecting to cancel into free.

Scaling note: cache makes repeat plays instant and free. The expensive
path is only the first analysis of a song (~5-15s CPU for a 4-min track
with final0 on modest hardware; measured 7.9s for 32s synthetic in dev
sandbox including decode — real songs vary). One instance is enough until
concurrent first-analyses queue up; then add a job queue before paying
for anything.

## Attribution
Beat This! — Foscarin, Schluter, Widmer (CPJKU, ISMIR 2024), MIT.
ONNX conversion: Chokkov/beat-this-onnx (pinned SHA-256 in fetch_model.sh).
Upstream training-data caveat applies; see NOTICE-BEATIFY.md.

## Best-of-best free stack (2026-12-27 upgrade)
Render free = 512 MB RAM / 0.1 CPU. Within that, the strongest
commercial-safe free stack is: **Beat This! final0** (MIT, SOTA beat/
downbeat) + classical novelty structure with chroma-repetition labels
+ vocal/key heuristics + DJ features computed from cached analyses:
bass-swap in/out timing (low-band step, downbeat-snapped),
phrase/vocal/key reranked mix candidates, tempo half/double guard with
confidence, downbeat confidence, loudness gain-to-target (-14 dBFS RMS)
and energy arc. `POST /clash {track_a, track_b, crossfade_s}` returns
the lowest vocal-clash crossfade window plus Camelot distance,
tempo-stretch %, gain adjustment and overall transition score — both
tracks must already be cached.

Heavier models deliberately excluded, honestly:
- **HTDemucs** (MIT): ~166 MB fp16 weights, separation on 0.1 CPU takes
  many minutes/song and risks OOM beside the 83 MB beat model.
- **Mel-Band RoFormer** (~913 MB checkpoint): exceeds 512 MB RAM alone.
- **All-In-One** (MIT): needs Demucs stems + PyTorch/NATTEN/madmom;
  madmom weights are non-commercial and the stack will not fit.
- **SongFormer**: checkpoint embeds MuQ weights, CC-BY-NC
  (non-commercial) and ~0.7B params / GBs of RAM.
- **Essentia/madmom weights**: non-commercial licenses.
Adding any of these would break the free tier or the license, so the
server extracts maximum DJ value from the model that fits.
