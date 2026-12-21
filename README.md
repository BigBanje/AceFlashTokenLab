# ACE Flash Token Lab

Custom ComfyUI nodes for **ACE Music V1 Flash** — extend & repaint sections, steer style harder, clean up audio hiss, and work directly with `.abc` scores.

---

## Audio Examples

<!-- GitHub tip: Drag any .mp4 clip (from make_github_clip.ps1) directly into this README in GitHub's web editor to embed a native inline audio player. -->

| Feature | Before (Stock ACE) | After (Token Lab) | Notes |
| --- | --- | --- | --- |
| **Style Steering** (`style_strength`) | *(add clip)* | *(add clip)* | Same prompt & seed (`0.0` vs `1.3`) |
| **Extend Song** | *(add clip)* | *(add clip)* | Locked intro/verse → extended outro |
| **Rewrite Middle** | *(add clip)* | *(add clip)* | Swapped middle lyrics, rest locked bit-for-bit |
| **Audio Cleanup** (`Hissyfilter`) | *(add clip)* | *(add clip)* | Raw decoder vs optional 48 kHz post-filter |
| **`.abc` Score Control** (`score_adherence`) | *(add clip)* | *(add clip)* | Loose (`0.5`) vs tight (`1.4`) score lock |

---

## Workflows

Drag any file from [`workflows/`](workflows/) into ComfyUI:

| Workflow | What it does |
| --- | --- |
| **[`1 - Music Generator.json`](workflows/1%20-%20Music%20Generator.json)** | **Start here.** Text-to-music and `.abc` covers. Auto-saves every take for extending or remixing later. |
| **[`2 - Audio to ABC.json`](workflows/2%20-%20Audio%20to%20ABC.json)** | Transcribe any audio file to `.abc` with SheetSage2 and export clean score treatments. |
| **[`3 - Token Remix.json`](workflows/3%20-%20Token%20Remix.json)** | Re-render a saved take's exact performance with a new recording/mix description or seed. |
| **[`4 - Extend & Repaint.json`](workflows/4%20-%20Extend%20%26%20Repaint.json)** | Extend a saved take past its end or rewrite lyrics in the middle while locking the rest bit-for-bit. |

---

## Install

- **ComfyUI Manager:** **Install via Git URL** → `https://github.com/BigBanje/AceFlashTokenLab` → restart ComfyUI.
- **Manual (`git clone`):** Run inside `ComfyUI/custom_nodes/` and restart ComfyUI:
  ```bash
  git clone https://github.com/BigBanje/AceFlashTokenLab.git
  ```
- **ZIP:** Download the latest release from **Releases**, extract `ACEFlashTokenLab` into `ComfyUI/custom_nodes/`, and restart ComfyUI.

---

<details>
<summary><strong>Controls &amp; Optional Weights</strong></summary>

### Main Sliders (`ACE Flash · Guided Music Generator`)
- **`duration` / `bpm` / `key` / `time_signature` / `language`** *(default `0` / `Auto`)* — Auto-imports from uploaded `.abc` (or defaults to 30 s with no `.abc`). Set manually to override.
- **`style_strength`** *(default `0.0` = off, 1× speed)* — Raise to `1.0 – 1.6` to push ACE harder toward your `caption` and away from `negative_caption` (~2× LM time).
- **`score_adherence`** *(default `1.0` = normal, 1× speed)* — Lower (`0.4 – 0.7`) for looser `.abc` inspiration; raise (`1.2 – 1.5`) for stricter lock. `Melody only (lock chords)` keeps chords fixed while loosening melody.
- **Expert knobs:** Uses stock ACE Flash sampling by default. Wire the optional **`ACE Flash · Advanced Options`** node for guidance schedules, timeline crossfades, KV precision, or manual sampler overrides.

### Extend & Repaint (`ACE Flash · Section Repaint / Extend`)
- **`Extend song`** — Locks `0 .. start_seconds` bit-for-bit and generates new music/lyrics out to `end_seconds` (new total length).
- **`Rewrite middle`** — Locks both `0 .. start_seconds` and `end_seconds .. end`, rewriting only the window between them.
- Tip: Place cuts cleanly between vocal phrases, and leave `caption` blank to match the original singer and mix. Every output saves a new take so you can chain multiple edits.

### Optional Model Weights (drop into `ComfyUI/models/audio_encoders/`)
- **Hissyfilter** (cleaner 48 kHz audio; safely bypassed if missing): download `hissyfilter.safetensors` from [`mcnameface/ACE-Music-v1-Flash-hissyfilter`](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-hissyfilter).
- **SheetSage2** (only needed for `2 - Audio to ABC.json`): place `sheetsage2_bf16.safetensors` in `ComfyUI/models/audio_encoders/`.

</details>

---

## Credits & License
- **ACE Flash Token Lab:** MIT License.
- **Hissyfilter (`hissyfilter_model.py`):** Adapted from [`mcnameface/ACE-Music-v1-Flash-hissyfilter`](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-hissyfilter) (Apache 2.0; optional weights governed by the ACE Music v1 Flash Community License Agreement).
- **ACE Music V1 Flash:** Built for [ACE Music](https://acemusic.ai) (ACE Music v1 Flash Community License Agreement, © 2026 TimeDomain, Inc.).
