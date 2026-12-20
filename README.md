# ACE Flash Token Lab

A ComfyUI custom node pack that gives you **stronger style steering, cleaner audio, and effortless `.abc` workflows** for **ACE Music V1 Flash**.

---

### What's Included
- **Stronger style & vocal control (`style_strength` + `negative_caption`):** Push ACE harder toward the exact genre, voice, instruments, and production you describe. Optional negative steering away from traits you don't want *(experimental)*.
- **Cleaner audio (`sampler_preset` + optional `Hissyfilter`):** Sharper voices and quieter backgrounds during token generation, plus optional 48 kHz post-filtering via [`mcnameface/ACE-Music-v1-Flash-hissyfilter`](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-hissyfilter) (drop `hissyfilter.safetensors` into `ComfyUI/models/audio_encoders/` to enable; safely bypassed if not downloaded).
- **Real `.abc` uploads & auto-imported song settings:** Upload `.abc` files straight from your computer—BPM, key, time signature, and song duration import automatically. Transpose keys, scale tempo, move vocals to instrumental, or dial how closely ACE follows the score (`score_adherence`).
- **Audio to ABC converter:** Transcribe any song into an `.abc` score with SheetSage2 and instantly export different treatments (original, vocal-to-instrumental, vocals removed, chords only) without re-transcribing.
- **Token Remix *(experimental)*:** Automatically saves each take's performance as an `.acetok.json` file so you can re-render that exact melody and phrasing with a different mix/recording description or KSampler seed.

---

## Quick Install

### Option 1 — ComfyUI Manager
Open **ComfyUI Manager → Install via Git URL**, paste:
```text
https://github.com/BigBanje/AceFlashTokenLab
```
and restart ComfyUI.

### Option 2 — `git clone`
Run this inside your `ComfyUI/custom_nodes/` folder, then restart ComfyUI:
```bash
git clone https://github.com/BigBanje/AceFlashTokenLab.git
```

### Option 3 — ZIP Download
Download `ACEFlashTokenLab_v1.0.zip` from **Releases**, extract the `ACEFlashTokenLab` folder into `ComfyUI/custom_nodes/`, and restart ComfyUI.

---

## Getting Started (3 Workflows)

Drag any workflow from `workflows/` straight into ComfyUI:

1. **`1 - Music Generator.json`** *(Start here)*  
   Ready to run out of the box—handles both text-to-music and `.abc` covers. Type your `caption` and `lyrics` (or upload an `.abc` file on the left), and click **Queue**.
2. **`2 - Audio to ABC.json`**  
   Convert any audio file into an `.abc` score using SheetSage2 (`sheetsage2_bf16.safetensors` in `ComfyUI/models/audio_encoders/`), optionally transpose/re-treat it, and save to `ComfyUI/output/scores/`.
3. **`3 - Token Remix.json`** *(experimental)*  
   Pick any saved take from the dropdown (`Refresh takes`) and re-render that exact performance with a different recording/mix description or KSampler seed.

---

## What the Main Sliders Do

On **`ACE Flash · Guided Music Generator`**:

- **`duration` / `bpm` / `key` / `time_signature` / `language`** *(default `0` / `Auto`)*  
  - Leave at `0` / `Auto` to automatically import BPM, key, time signature, and full length from your uploaded `.abc` (or default to 30 s with no `.abc`).  
  - Or set any of them directly to lock tempo, key, meter, language, or length.
- **`style_strength`** *(default `0.0` = off, 1× speed)*  
  - **`0.0`:** Off (fastest, standard prompt strength).  
  - **`1.0 – 1.6`:** Makes ACE commit much harder to your `caption` (and steer away from `negative_caption` if filled in; ~2× LM time).  
  - **`2.0+`:** Can start sounding strained.
- **`negative_caption`** *(optional, blank by default; active when `style_strength > 0`)*  
  - Leave blank to simply boost your main `caption`.  
  - Or list traits to avoid (e.g., *"washed-out reverb, harsh compressed mix, thin synth brass"*).
- **`score_adherence`** *(default `1.0` = normal, 1× speed; for `.abc` scores)*  
  - **`1.0`:** Normal score following (fastest, no extra pass).  
  - **`0.4 – 0.7`:** Looser inspiration from your `.abc`.  
  - **`1.2 – 1.5`:** Tighter lock to your `.abc`.  
  - **`score_adherence_mode`** *(default `Full score`)*: `Full score` loosens/tightens both chords and melody; `Melody only (lock chords)` keeps chords fixed.
- **`sampler_preset`** *(default `Clean & Expressive`)*  
  - **`Clean & Expressive`:** Cleaner quiet sections and livelier phrasing.  
  - **`Clean & Steady`:** More stable and predictable.  
  - **`Expressive & Bold`:** More variety while preventing stuck loops.  
  - **`Native ComfyUI`:** Stock ComfyUI sampling for direct A/B comparison.

Want deeper knobs (guidance schedules, timeline caption crossfade, prefix continuation, KV precision, or manual sampler overrides)? Add the optional **`ACE Flash · Advanced Options`** node and wire it into `advanced_options`.

---

## Credits & License
- **ACE Flash Token Lab:** MIT License — free to use, modify, and share.
- **Hissyfilter (`hissyfilter_model.py`):** Adapted from [`mcnameface/ACE-Music-v1-Flash-hissyfilter`](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-hissyfilter) under the **Apache License 2.0**. The optional `hissyfilter.safetensors` weights are not bundled in this repository and are governed by the ACE Music v1 Flash Community License Agreement.
- **ACE Music V1 Flash:** Built for [ACE Music](https://acemusic.ai) (ACE Music v1 Flash Community License Agreement, Copyright © 2026 TimeDomain, Inc.).
