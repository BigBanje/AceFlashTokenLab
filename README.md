# ACE Flash Token Lab

A ComfyUI custom node pack that gives you **more musical control, cleaner audio, and stronger style steering** for **ACE Music V1 Flash**.

---

### The tools:
- **Stronger style & vocal control (`style_strength` + `negative_caption`):** Push ACE harder toward the exact genre, voice, instruments, and production you describe. Optional "negative prompting" from traits you don't want (experimental).
- **Cleaner vocals & quieter backgrounds (`sampler_preset` + optional `Hissyfilter`):** Sharper voices with less muffle and static, plus optional 48 kHz post-filtering via [`mcnameface/ACE-Music-v1-Flash-hissyfilter`](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-hissyfilter) (place `hissyfilter.safetensors` in `ComfyUI/models/audio_encoders/` to enable; safely bypassed if not downloaded).
- **Turn ABC scores into flexible inspiration (`score_adherence`):** Adjust how much your .abc influences the generated song.
- **Upgrade simple ABC scores (`Creative ABC Arranger`):** Add richer chords (slash bass, jazz extensions, turnarounds), simplify busy melodies, add instrumental counterlines, or transpose keys in one click. (experimental)
- **Audio to ABC converter (`Audio to ABC`):** Transcribe any audio track into an `.abc` score with SheetSage2, then export it as original, vocal-to-instrumental, vocals removed, or chords only—re-exporting different treatments instantly without re-transcribing.
- **Save & re-mix your favorite takes (`Token Replay Studio`):** Save the exact musical performance of a take you love, then re-render it with different recording/mix descriptions or seeds in seconds—without losing the melody or phrasing.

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

## Getting Started (4 Workflows)

Drag any workflow from the `workflows/` folder straight into ComfyUI:

1. **`1 - Music Generator.json`** *(Start here)*  
   Ready to run out of the box. Type your `caption` and `lyrics`, click **Queue**, and listen.
2. **`2 - ABC Cover & Arranger.json`**  
   Upload any `.abc` score (automatically imports BPM, key, time signature, and optional full-song duration when `duration = 0`), optionally enrich its chords or simplify its melody, and dial how closely ACE follows it.
3. **`3 - Audio to ABC.json`**  
   Transcribe any audio file into an ACE-compatible `.abc` score using SheetSage2 (`sheetsage2_bf16.safetensors` in `ComfyUI/models/audio_encoders/`), choose a score treatment, and save it straight to `ComfyUI/output/scores/`.
4. **`4 - Token Remix.json`**  
   Load any saved `.acetok.json` take from `ComfyUI/output/ace_tokens/` and re-render that exact performance with a different recording/mix prompt or KSampler seed.

---

## What the Main Sliders Do

On **`ACE Flash · Guided Music Generator`**:

- **`duration` / `bpm` / `key` / `time_signature` / `language`** *(default `0` / `Auto`)*  
  - Leave at `0` / `Auto` to automatically import BPM, key, time signature, and full song length from your uploaded `.abc` file (or let ACE choose on a 30 s default if no `.abc` is loaded).  
  - Or set any of them directly to lock tempo, key, meter, language, or length yourself.
- **`style_strength`** *(default `1.2`)*  
  - **Higher (`1.0 – 1.6`):** Makes ACE commit much harder to your `caption` (and steer away from `negative_caption` if you filled it in).  
  - **`0.0`:** Turns style steering off.  
  - **Too high (`2.0+`):** Can start sounding strained.
- **`negative_caption`** *(optional, blank by default)*  
  - Leave blank to simply boost your main `caption`.  
  - Or list anything you want to avoid (e.g., *"washed-out reverb, harsh compressed mix, thin synth brass, generic bright vocals"*).
- **`score_adherence`** *(default `1.0`, for ABC scores)*  
  - **`0.4 – 0.7`:** Uses your score as loose inspiration (keeps your chords locked by default while letting the melody breathe).  
  - **`1.0`:** Standard score following.  
  - **`1.2 – 1.5`:** Locks more tightly to your exact notes.
- **`sampler_preset`** *(default `Clean & Expressive`)*  
  - **`Clean & Expressive`:** Best all-rounder—cleaner quiet sections and livelier phrasing.  
  - **`Clean & Steady`:** Most stable and predictable.  
  - **`Expressive & Bold`:** More creative variety while still preventing stuck loops.  
  - **`Native ComfyUI`:** Stock ComfyUI sampling for direct A/B comparison.

Want deeper knobs (time-varying caption crossfades, continuing a song from a specific timestamp, custom guidance schedules, or manual sampler settings)? Connect the optional **`ACE Flash · Advanced Options`** node.

---

## Credits & License
- **ACE Flash Token Lab:** MIT License — free to use, modify, and share.
- **Hissyfilter (`hissyfilter_model.py`):** Adapted from [`mcnameface/ACE-Music-v1-Flash-hissyfilter`](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-hissyfilter) under the **Apache License 2.0**. The optional `hissyfilter.safetensors` weights are not bundled in this repository and are governed by the ACE Music v1 Flash Community License Agreement.
- **ACE Music V1 Flash:** Built for [ACE Music](https://acemusic.ai) (ACE Music v1 Flash Community License Agreement, Copyright © 2026 TimeDomain, Inc.).
