# ACE Flash Token Lab (ComfyUI Custom Nodes)

Creative control and output-quality nodes for **ACE Music V1 Flash** in ComfyUI—requiring **no core ComfyUI patches** and **no model retraining**.

### What It Adds
- **Contrastive Style Steering (`style_strength` + optional `negative_caption`):** Steers ACE's music-token language model much more strongly toward your target genre, instrumentation, vocal delivery, and production—and optionally pushes away from any traits you want to avoid (e.g., muddy reverb, overly polished radio mix, harsh distortion, or generic genre clichés). Works across any genre, vocal or instrumental.
- **True ABC Score Adherence Control (`score_adherence`):** Turn an imported ABC score into loose melodic inspiration (`0.4–0.7`) while keeping chords locked, or tighten it (`1.2–1.5`) for stricter fidelity.
- **Cleaner Audio & Expressive Phrasing (`sampler_preset`):** Replaces ComfyUI's aggressive exponential repetition penalty with sustain-safe repetition control, `min_p`, and entropy-adaptive temperature for cleaner quiet passages and more natural dynamics.
- **Creative ABC Arranger:** Enrich simple chord progressions with melody-safe slash bass, jazz extensions, turnarounds, countermelodies, ostinatos, melodic skeletons, and transposition.
- **Music Token Studio:** Save and reload exact 25 Hz music tokens (`.acetok.json`) to re-render the exact same musical take with different recording/mix captions or sampler seeds, or continue a track cleanly from any timestamp.

---

## Installation

### Option A — Copy into `ComfyUI/custom_nodes`
Copy the `ACEFlashTokenLab` folder into your `ComfyUI/custom_nodes/` directory and restart ComfyUI. No extra `pip` packages are needed beyond standard ComfyUI.

### Option B — Windows Junction (Local Dev)
```powershell
powershell -ExecutionPolicy Bypass -File c:\ComfyUI\Development\ACEFlashTokenLab\install_to_comfyui.ps1
```
Restart ComfyUI. To uninstall:
```powershell
powershell -ExecutionPolicy Bypass -File c:\ComfyUI\Development\ACEFlashTokenLab\install_to_comfyui.ps1 -Uninstall
```

---

## Included Workflows (`workflows/`)

1. **`ACE_Flash_Guided_Studio.json`** *(Start here)* — Clean text/lyrics-to-song workflow with `style_strength = 1.2` and `Clean & Expressive` sampling ready out of the box.
2. **`ACE_Flash_ABC_Cover_Studio.json`** — Paste any SheetSage2 or ACE ABC score into **Creative ABC Arranger**, enrich its harmony or instrumental lines, and dial `score_adherence` from loose inspiration to strict lock.
3. **`ACE_Flash_Token_Replay_Studio.json`** — Load a saved `.acetok.json` take and re-render the exact same musical performance with a new mix/production caption or different KSampler settings in seconds.

---

## Quick Control Guide (`ACE Flash · Guided Music Generator`)

| Setting | Default | What happens when you change it |
|---|---|---|
| **`style_strength`** | `1.2` | Steers vocals, instruments, and production harder toward `caption` (and away from `negative_caption` if filled in). `0.0` = off; `1.0–1.6` = sweet spot; `> 2.0` can sound strained. |
| **`negative_caption`** | *(blank)* | Optional traits to push away from—for example *"overcompressed glossy mix"*, *"washed-out reverb"*, *"harsh distortion"*, or *"generic bright vocals"*. Leave blank to simply amplify adherence to `caption`. |
| **`score_adherence`** | `1.0` | Only active when using an ABC score. `1.0` = normal (fastest); `0.4–0.7` = loose inspiration; `1.2–1.5` = tighter lock. |
| **`score_adherence_mode`** | `Melody only (lock chords)` | Keeps your chord progression and bar structure fixed while loosening/tightening the melody (falls back to `Full score` automatically for non-standard ABC). |
| **`sampler_preset`** | `Clean & Expressive` | `Clean & Expressive` (cleaner quiet passages + lively phrasing), `Clean & Steady` (most stable), `Expressive & Bold` (motif-safe, higher variety), `Native ComfyUI` (stock behavior). |
| **`advanced_options`** | *(optional)* | Connect **`ACE Flash · Advanced Options`** only if you want expert controls: guidance schedules, `apc_beta`, time-varying `timeline_caption_b` crossfades, separate `dit_caption_override`, song prefix continuation, `loop_depth`, `kv_cache_mode`, or manual sampler overrides. |

---

## Nodes (`audio/ACE Flash Token Lab`)
- **`ACE Flash · Guided Music Generator`** — Main simplified generator.
- **`ACE Flash · Advanced Options`** — Optional expert plug-in for schedules, timeline crossfades, prefix continuation, and manual sampler/precision controls.
- **`ACE Flash · Creative ABC Arranger`** — Round-trip-verified harmonic enrichment, melody skeletons, instrumental counterlines, and transposition.
- **`ACE Flash · Save Token Bundle`** / **`Load Token Bundle`** — Lossless `.acetok.json` token storage with SHA-256 verification.
- **`ACE Flash · Recondition Frozen Tokens (DiT)`** — Re-render saved tokens with decoupled DiT captions or aligned negative CFG.

*(For technical architecture notes and experimental methodology, see `RESEARCH_ROADMAP.md`.)*

## Running Tests
```powershell
python -m unittest discover -s c:\ComfyUI\Development\ACEFlashTokenLab\tests -v
```
