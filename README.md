# Bird ID

Unlimited bird identification by sound and photo — a personal, ad-free
alternative to Merlin Bird ID's paid corners, running on Andrew's own
hardware. Born Dec 15, 2026 after Grandpa showed off Merlin.

## How it works

Think of it like a restaurant: the NUC is the front counter, the Windows
PC (FREEHPGAMER) is the kitchen with the big ovens.

- **`server.py` (NUC)** serves the page (Sound / Photo / Life List tabs),
  stores the life list, and forwards uploads to the worker. Tailnet-only
  via Tailscale Serve on port **8489** → local `127.0.0.1:8129`. It is in
  the Service Launcher fleet. Never Funnel this.
- **`worker.py` (Windows PC)** does the identifying, because the NUC has
  ~725 MB RAM free and the PC has ~34 GB. It binds to the Tailscale IP
  `100.64.20.50:8489` and requires a shared token (`config.json`, not in
  git) that the NUC server presents.

## Models (downloaded separately, never committed)

- **Sound — BirdNET+ V3.0** acoustic ONNX FP16 via the official
  [`birdnet`](https://pypi.org/project/birdnet/) package (11,725 classes).
  Model weights Apache-2.0 (Cornell Lab of Ornithology / BirdNET team).
  Audio is decoded with ffmpeg to 32 kHz mono WAV and analyzed in
  3-second windows. Optional BirdNET geomodel reranks by location +
  season when the browser shares location.
- **Photo — WingCLIP-0.3** int8 ONNX (11,167 species, 86.9% top-1 on
  NABirds) with its frozen text classifier, from
  [johnlian/WingCLIP-0.3](https://huggingface.co/johnlian/WingCLIP-0.3).
  Weights CC BY-NC 4.0 (trained on iNaturalist Open Data) — personal,
  non-commercial use only, with attribution in the page footer.

Model files live in `C:\AI\bird-id\models` on the PC:
`wingclip_visual_int8.onnx`, `wingclip_visual_int8.data`,
`text_classifier_fp32.npy`, `wingclip_labels.json`. BirdNET downloads
itself on first use via the package.

## Run

NUC: OpenRC service `bird-id` (`python3 server.py`, `PORT` env, default
8129). Worker URL/token via `BIRD_WORKER_URL` / `config.json`.

Windows: Scheduled Task `Bird ID Worker` at logon/boot running
`python C:\AI\bird-id\worker.py`, log at `C:\AI\bird-id\worker.log`.
Deps: `pip install birdnet onnxruntime pillow` + ffmpeg on PATH.

## Honest limits

- Percentages for photos are relative match strength among top
  candidates, not calibrated certainty. WingCLIP has no "not a bird"
  class — feed it a dog, get a bird.
- Sound confidence is BirdNET's score; distant/overlapping calls and
  look-alike species can fool it. Location reranking helps, never hides.
- If FREEHPGAMER is asleep/off, the page says so instead of hanging.

Version: see `VERSION` (1.0.1 centers the Sound / Photo / Life List tabs
on one line on phones).
