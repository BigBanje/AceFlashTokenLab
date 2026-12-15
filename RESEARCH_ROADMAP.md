# ACE Music V1 Flash — Source-Grounded R&D Assessment & Experimental Roadmap

See also `README.md` for installation and quick-start instructions.

## Architectural Summary (Verified Against Installed ComfyUI Source)

1. **`FlashLM` (`comfy/text_encoders/ace_music_flash.py`, `qwen35.py`)**
   - 24-layer hybrid Qwen3.5-2B backbone: **18 `GatedDeltaNet` linear-attention layers** + **6 `GatedAttention` full-attention layers** (indices `3, 7, 11, 15, 19, 23`, only 2 KV heads, `head_dim=256`, 25% partial RoPE).
   - Looped middle core (`layers[:8] + layers[8:16] * loop_depth + layers[16:]`, default `loop_depth=2` -> 32 effective visits) with orthogonal-projection anchor recurrence `inject(visit)` using `initial_state(24576, 2048)`, `projection`, `scale`, and `decay`.
   - Separate KV/DeltaNet cache per visit -> `loop_depth` must remain fixed within a sequence.
   - Dual-regime training: explicitly supports both `use_abc: true` and `use_abc: false` over the identical 32,770-entry reduced music+STOP head (`STOPS=(248044, 248046)` + `248077..280844`, 25 Hz = 40 ms/token).
   - **Native sampler pathology (`ace_music_flash.py:43, 197, 207-218`):** `1.2 ** count` exponential non-shift-invariant multiplicative repetition penalty over a 50-token (2.0 s) window with no `min_p` floor, which can crush legitimate sustained/quiet tokens and force off-manifold tail codes into the DiT.
   - **Hidden KV precision factor (`qwen35.py:498-503`):** the 6 full-attention layers may default to `Int8FixedKVCache` on BF16 GPUs when `comfy_kitchen_attention_enabled()` is on.

2. **`AceMusicFlashDiT` (`comfy/ldm/ace/music_flash.py`, `model_base.py`)**
   - 24-layer bidirectional hybrid Qwen3.5 (layers `1, 5, 9, 13, 17, 21` flip sequence order) + 6 `RefinerBlock`s (`18..23`, 16-slot learned memory bank scaled by `refiner_scale`).
   - Takes `prompt_encoder` (from YAML plan `caption` + metas), `lyrics_encoder`, and additive `hk_music_token_embed(codes)` (32,768 x 512 -> 2048). Never sees ABC directly.
   - Contains dormant `src_proj(source)` + `mask_embed(2, 2048)` weights suitable for Phase-2 latent-conditioned continuation / selective repainting (currently hardcoded to `silence_latents` and all-1s mask in ComfyUI).

3. **`AceMusicFlashDecoder` (`comfy/ldm/ace/music_flash_decoder.py`)**
   - Decode-only FoldedSnake spectral ConvNet + iSTFT (48 kHz stereo, 1920 samples/frame). Existing local audit already confirmed FP16 vs FP32 differs by -55.68 dB RMS with 0.0 chunk-join delta -> not the primary quality bottleneck.

## Priority Experimental Sequence (E1 -> E7)

1. **E1 (Sampler & Quiet-Passage Static Ablation — 1.0x speed):** `native_exp` vs `additive_capped` (+ sustain protection + `min_p=0.05`) vs `motif_safe_antistall` vs Entropy-Adaptive Temp (`0.80–1.15`).
2. **E2 (Factored Score Adherence Sweep):** `full_vs_chords_only` vs `full_vs_no_abc` across `score_guidance_scale in {0.0, 0.4, 0.7, 1.0, 1.4}` vs Creative ABC `phrase_anchors`.
3. **E3 (Anti-Generic Contrastive Style Guidance):** `style_guidance_scale in {0.0, 0.35, 0.65, 1.0}` with APC (`0.0` vs `0.05` ablation) and `front_loaded` early-release schedule (`floor_ratio=0.0`).
4. **E4 (Creative ABC Arranger):** Reharmonization (`slash_bass_voice_leading`, `jazz_extensions`, `turnarounds`, `modal_interchange`) + `V: Ins` counterpoint/ostinato on SheetSage2 2-chord transcriptions.
5. **E5 (Music Token Studio — LM vs DiT Division of Labor):** Frozen `.acetok.json` (`codes_sha256` identical) with `dit_caption_override` and code-aligned DiT Prompt-CFG (`cfg in {1.0, 1.3, 1.8}`).
6. **E6 (KV-Cache Precision & Loop Depth):** `kv_cache_mode` (`auto` vs `bf16_exact`) and `loop_depth in {1, 2, 3, 4}` on 60–120 s tracks.
7. **E7 (Time-Varying Timeline & Exact Prefix Continuation):** `timeline_caption_b` ramp and exact prefix-continued retakes from `split_seconds`.
