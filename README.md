# ACE Flash Token Lab

Custom ComfyUI nodes for **ACE Music V1 Flash** — extend & repaint sections, steer style harder, control `.abc` adherence, and save self-contained `.flac` songs that carry their own settings and tokens inside.

---

## Audio Examples

<!-- GitHub tip: Drag any .mp4 clip (from make_github_clip.ps1) directly into this README in GitHub's web editor to embed a native inline audio player. -->

| Feature | Before (Stock ACE) | After (Token Lab) | Notes |
| --- | --- | --- | --- |
| **Style Steering** (`style_strength`) | https://github.com/user-attachments/assets/593db310-206e-43ec-98ab-354e3575cd6d | https://github.com/user-attachments/assets/ff3eb9f7-8352-4823-9e92-53a0bed4a233
| Same prompt & seed (`0.0` vs `1.3` + `negative: soft voice`) |
| **`.abc` Score Control** (`score_adherence`) | https://github.com/user-attachments/assets/7b2af3cd-a7fa-41df-8c4e-3ca8aba54f73 | https://github.com/user-attachments/assets/c86b7efa-d76f-4131-b391-17858d4aba77 | *Flight of the Bumblebee*: stock `1.0` (drifts) vs `1.4` (faithful lock) |
| **Extend Song** | https://github.com/user-attachments/assets/39549909-8d09-449f-b842-dbea03baae5f | https://github.com/user-attachments/assets/5fe762e9-cebd-4943-a4a0-2176bd6e2b5e | 15s string quartet locked → naturally transitions into solo piano |
| **Rewrite Middle** | https://github.com/user-attachments/assets/010aba30-e36e-4075-a1e7-2454ac3248e3 | https://github.com/user-attachments/assets/e81cbae9-8c97-4f49-87c3-211a85499af9 | Swapped `16.2s–31.2s` lyrics; intro & chorus locked bit-for-bit |
| **Token Remix** (`3 - Token Remix`) | https://github.com/user-attachments/assets/e9d29004-13ff-4f62-a4b4-bf6536d1165a | https://github.com/user-attachments/assets/59a27258-66a8-42ee-8f2e-1c6b8f4f88e8 | Same exact song & lyrics; 7s KSampler reroll + `Hissyfilter 1.5` cleans grainy harmonies |
| **Audio Cleanup** (`Hissyfilter`) | https://github.com/user-attachments/assets/a5f90884-8f3e-4c53-b2e3-b13f9834eb6e | https://github.com/user-attachments/assets/50b6b942-4d05-41b9-89db-6f5aafc1c292 | Raw decoder (`0.0`) vs optional 48 kHz post-filter (`1.5`) |

---

## Self-Contained `.flac` Songs (Embedded Takes)

Just like ComfyUI PNGs carry their workflow inside the image, **`ACE Flash · Save Song (FLAC)`** embeds your song's **generation settings, lyrics, music tokens, and lossless audio fingerprint** inside a standard FLAC metadata block (~9% size overhead; plays normally in every music player and browser).

- **No separate token folders to match up:** Listen to your `.flac` folder, rename or organize your favorites, and come back to any song weeks later.
- **Recall settings from any past song:** Click **`Import settings from song (.flac)`** on **`Guided Music Generator`** to load a previous song's exact prompt, negative caption, lyrics, seed, and sliders without reusing its audio.
- **Extend, rewrite, or remix any past song:** Click **`Upload song (.flac)`** on **`Load Song / Take`** in Workflows `3` or `4` to open any saved `.flac` directly.

---

## Workflows

Drag any file from [`workflows/`](workflows/) into ComfyUI:

| Workflow | What it does |
| --- | --- |
| **[`1 - Music Generator.json`](workflows/1%20-%20Music%20Generator.json)** | **Start here.** Text-to-music and `.abc` covers. Saves every song as a self-contained `.flac` ready to recall, extend, or remix later. |
| **[`2 - Audio to ABC.json`](workflows/2%20-%20Audio%20to%20ABC.json)** | Transcribe any audio file to `.abc` with SheetSage2 and export clean score treatments. |
| **[`3 - Token Remix.json`](workflows/3%20-%20Token%20Remix.json)** | Load any saved `.flac` song and do a ~7-second targeted KSampler re-roll (new seed or mix description) while keeping 100% of the melody, lyrics, and phrasing locked. |
| **[`4 - Extend & Repaint.json`](workflows/4%20-%20Extend%20%26%20Repaint.json)** | Load any saved `.flac` song, then extend past its end or rewrite lyrics in the middle while locking the rest bit-for-bit. |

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
- **`score_adherence`** *(default `1.0` = moderate influence, stock ACE — can drift on complex scores)* — Lower (`0.4 – 0.7`) for loose `.abc` inspiration; raise (`1.3 – 1.5`) for faithful score lock. `Melody only (lock chords)` keeps chords fixed while loosening melody.
- **Expert knobs:** Uses stock ACE Flash sampling by default. Wire the optional **`ACE Flash · Advanced Options`** node for guidance schedules, timeline crossfades, KV precision, or manual sampler overrides.

### Extend & Repaint (`ACE Flash · Section Repaint / Extend`)
- **`Extend song`** — Locks `0 .. start_seconds` bit-for-bit and generates new music/lyrics out to `end_seconds` (new total length).
- **`Rewrite middle`** — Locks both `0 .. start_seconds` and `end_seconds .. end`, rewriting only the window between them.
- Tip: Place cuts cleanly between vocal phrases, and leave `caption` blank to match the original singer and mix. Every output saves as a new self-contained `.flac` so you can chain multiple edits.

### Optional Model Weights (drop into `ComfyUI/models/audio_encoders/`)
- **Hissyfilter** (subtle 48 kHz decoder de-crackler; safely bypassed if missing): download `hissyfilter.safetensors` from [`mcnameface/ACE-Music-v1-Flash-hissyfilter`](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-hissyfilter). Default strength `1.0`; bump up to `1.5` for dense harmonies or reverb tails (avoid going past `1.5`).
- **SheetSage2** (only needed for `2 - Audio to ABC.json`): place `sheetsage2_bf16.safetensors` in `ComfyUI/models/audio_encoders/`.
- **Vocal grain tip:** If a take you love has grainy harmonies, open it in `3 - Token Remix.json` for a ~7-second KSampler re-roll with `Hissyfilter 1.5` — or wire `Advanced Options` and try `style_schedule = front_loaded` or `temperature = 0.85` when using high `style_strength`.

</details>

---

## Credits & License
- **ACE Flash Token Lab:** MIT License.
- **Hissyfilter (`hissyfilter_model.py`):** Adapted from [`mcnameface/ACE-Music-v1-Flash-hissyfilter`](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-hissyfilter) (Apache 2.0; optional weights governed by the ACE Music v1 Flash Community License Agreement).
- **ACE Music V1 Flash:** Built for [ACE Music](https://acemusic.ai) (ACE Music v1 Flash Community License Agreement, © 2026 TimeDomain, Inc.).
