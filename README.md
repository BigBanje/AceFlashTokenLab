# ACE Flash Token Lab

A ComfyUI custom node pack that gives you **more musical control, cleaner audio, and stronger style steering** for **ACE Music V1 Flash**—with no model retraining and no changes to ComfyUI core.

---

### Why Use This?
- **Stronger style & vocal control (`style_strength` + `negative_caption`):** Push ACE harder toward the exact genre, voice, instruments, and production you describe—and optionally push away from traits you don't want (like muddy reverb, overly glossy mixes, harsh distortion, or generic defaults).
- **Cleaner vocals & quieter backgrounds (`sampler_preset`):** Cuts down on quiet-passage static and muffled held notes while keeping phrasing natural and expressive.
- **Turn ABC scores into flexible inspiration (`score_adherence`):** Keep your chord progression locked while loosening the melody for fresh variations, or tighten it up when you want ACE to follow your notes closely.
- **Upgrade simple ABC scores (`Creative ABC Arranger`):** Add richer chords (slash bass, jazz extensions, turnarounds), simplify busy melodies, add instrumental counterlines, or transpose keys in one click.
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

*(No extra Python packages required—works with standard ComfyUI + ACE Music V1 Flash.)*

---

## Getting Started (3 Ready-to-Use Workflows)

Drag any workflow from the `workflows/` folder straight into ComfyUI:

1. **`ACE_Flash_Guided_Studio.json`** *(Start here)*  
   Ready to run out of the box. Type your `caption` and `lyrics`, click **Queue**, and listen.
2. **`ACE_Flash_ABC_Cover_Studio.json`**  
   Paste an ABC score (for example from SheetSage2 or ACE), optionally enrich its chords or simplify its melody, and dial how closely ACE follows it.
3. **`ACE_Flash_Token_Replay_Studio.json`**  
   Load any saved `.acetok.json` take from `ComfyUI/output/ace_tokens/` and re-render that exact performance with a different recording/mix prompt or KSampler seed.

---

## What the Main Sliders Do

On **`ACE Flash · Guided Music Generator`**:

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

Want deeper knobs (time-varying caption crossfades, continuing a song from a specific timestamp, custom guidance schedules, or manual sampler settings)? Connect the optional **`ACE Flash · Advanced Options`** node—otherwise you never need to touch it.

---

## License
MIT License — free to use, modify, and share.
