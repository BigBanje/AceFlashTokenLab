"""Non-invasive multi-stream FlashLM inference & DiT conditioning engine for ACE Music V1 Flash.

Operates strictly through ComfyUI's public/loaded `AceMusicFlashTextEncoder` object
(`clip.cond_stage_model`) without modifying or monkey-patching any core ComfyUI file.

Verified against:
  - `comfy/text_encoders/ace_music_flash.py`
  - `comfy/text_encoders/qwen35.py`
  - `comfy/text_encoders/llama.py`
  - `comfy/ldm/ace/music_flash.py`
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict
import json
import math
import re
import time
from typing import Any, Optional

import torch
import torch.nn.functional as F

from .abc_arranger import extract_abc_metadata, strip_melody_keep_chords
from .sampler_core import (
    FRAMES_PER_SECOND,
    NUM_STOPS,
    FrameTelemetry,
    MusicalSamplerConfig,
    RepetitionTracker,
    combine_guided_logits,
    sample_next_music_token,
)
from .token_bundle import make_token_bundle

INSTRUCTION = "Generate audio semantic tokens based on the given conditions:"
MUSIC_START = 248077
VOCAB = MUSIC_START + 32768
STOPS = (248044, 248046)


def normalize_lyrics_for_lm(lyrics: str) -> str:
    normalized = "\n".join(line.strip() for line in lyrics.splitlines())
    if not re.sub(r"\[[^\]]*\]", "", normalized).strip():
        return "[Instrumental]"
    return normalized


def build_lm_chat(caption: str, lyrics: str, use_abc: bool) -> str:
    normalized = normalize_lyrics_for_lm(lyrics)
    user = f"# Caption\n{caption.strip()}\n\n# Lyric\n{normalized}\n"[:4096]
    return (
        f"<|im_start|>system\n# Instruction\n{INSTRUCTION}<|im_end|>\n"
        f"<|im_start|>user\n{user}\n\n# Reference\nnone\nuse_abc: {str(bool(use_abc)).lower()}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def rewrite_plan_caption(plan_block: str, new_caption: str) -> str:
    """Replace only the YAML `caption:` scalar inside `<think>...</think>` cleanly.

    Keeps `bpm`, `duration`, `keyscale`, `language`, and `timesignature` identical across
    contrasted streams so negative/timeline streams never contradict their own `# Caption`.
    """
    body = plan_block.removeprefix("<think>").removesuffix("</think>").strip()
    escaped = json.dumps(new_caption.strip(), ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
    if re.search(r"(?m)^caption:.*$", body):
        body = re.sub(r"(?m)^caption:.*$", lambda _: f"caption: {escaped}", body, count=1)
    else:
        body = f"caption: {escaped}\n{body}"
    return f"<think>\n{body}\n</think>"


def build_music_prefix_text(
    *,
    caption: str,
    lyrics: str,
    plan_block: str,
    use_abc: bool,
    abc: str,
) -> str:
    effective_use_abc = bool(use_abc and abc.strip())
    chat = build_lm_chat(caption, lyrics, use_abc=effective_use_abc)
    prefix = chat + plan_block
    if effective_use_abc:
        prefix += "\n<abc>\n" + abc + "</abc>"
    return prefix + "\n\n"


def _normalize_language_override(language_override: str) -> str:
    raw = str(language_override or "").strip()
    if not raw or raw.lower() == "auto":
        return ""
    if raw.lower().startswith("zxx"):
        return "zxx"
    return raw.split()[0].strip()


def apply_metadata_to_plan(
    plan_block: str,
    meta: dict[str, Any],
    overrides: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Patch any non-None metadata fields (bpm, keyscale, timesignature, language, duration) into plan & meta."""
    if not overrides:
        return plan_block, meta

    body = plan_block.removeprefix("<think>").removesuffix("</think>").strip()
    updated_meta = dict(meta)

    def upsert(field: str, yaml_val: str) -> None:
        nonlocal body
        if re.search(rf"(?m)^{field}:.*$", body):
            body = re.sub(rf"(?m)^{field}:.*$", lambda _: f"{field}: {yaml_val}", body, count=1)
        else:
            body = f"{body}\n{field}: {yaml_val}"

    if overrides.get("bpm") is not None:
        bpm = int(overrides["bpm"])
        upsert("bpm", str(bpm))
        updated_meta["bpm"] = bpm
    if overrides.get("keyscale"):
        ks = str(overrides["keyscale"]).strip()
        upsert("keyscale", json.dumps(ks, ensure_ascii=False))
        updated_meta["keyscale"] = ks
    if overrides.get("timesignature") is not None:
        ts = int(overrides["timesignature"])
        upsert("timesignature", str(ts))
        updated_meta["timesignature"] = ts
    if overrides.get("language"):
        lang = str(overrides["language"]).strip()
        upsert("language", json.dumps(lang, ensure_ascii=False))
        updated_meta["language"] = lang
    if overrides.get("duration") is not None:
        dur_int = max(1, int(math.ceil(float(overrides["duration"]))))
        upsert("duration", str(dur_int))
        updated_meta["duration"] = float(overrides["duration"])

    return f"<think>\n{body}\n</think>", updated_meta


def apply_abc_metadata_to_plan(plan_block: str, meta: dict[str, Any], abc: str) -> tuple[str, dict[str, Any]]:
    """Sync BPM (Q:), keyscale (K:), and timesignature (M:) from an uploaded ABC score into plan & meta."""
    abc_meta = extract_abc_metadata(abc)
    if not abc_meta:
        return plan_block, meta
    return apply_metadata_to_plan(
        plan_block,
        meta,
        {k: abc_meta[k] for k in ("bpm", "keyscale", "timesignature") if k in abc_meta},
    )


def build_direct_plan_from_abc(
    *,
    caption: str,
    lyrics: str,
    duration: float,
    abc_meta: dict[str, Any],
    language_override: str = "",
) -> tuple[str, dict[str, Any]]:
    """Build a valid YAML plan directly from caption/lyrics + resolved metadata without running planner LLM."""
    lang = _normalize_language_override(language_override)
    if not lang:
        words = re.sub(r"\[[^\]]*\]", " ", lyrics).strip()
        lang = "en" if words else "zxx"

    def quote(s: str) -> str:
        return json.dumps(s, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")

    bpm = int(abc_meta["bpm"])
    keyscale = str(abc_meta["keyscale"])
    timesig = int(abc_meta["timesignature"])
    dur_yaml = max(1, int(math.ceil(float(duration))))
    lines = [
        f"bpm: {bpm}",
        f"caption: {quote(caption.strip())}",
        f"duration: {dur_yaml}",
        f"keyscale: {quote(keyscale)}",
        f"language: {quote(lang)}",
        f"timesignature: {timesig}",
    ]
    plan_block = "<think>\n" + "\n".join(lines) + "\n</think>"
    meta = {
        "bpm": bpm,
        "caption": caption.strip(),
        "duration": float(duration),
        "keyscale": keyscale,
        "language": lang,
        "timesignature": timesig,
    }
    return plan_block, meta


def resolve_plan_and_score(
    clip: Any,
    *,
    caption: str,
    lyrics: str,
    duration: float,
    seed: int,
    plan: str,
    use_abc: bool,
    abc: str,
    loop_depth: int,
    bpm_override: int = 0,
    key_override: str = "Auto",
    time_signature_override: str = "Auto",
    language_override: str = "Auto",
) -> tuple[str, dict[str, Any], str, bool, float]:
    """Resolve plan, ABC score, and effective duration (auto-syncing ABC headers and explicit user overrides)."""
    te = clip.cond_stage_model
    supplied_abc = bool(abc and abc.strip())
    abc_meta = extract_abc_metadata(abc) if supplied_abc else {}

    user_overrides: dict[str, Any] = {}
    if int(bpm_override or 0) > 0:
        user_overrides["bpm"] = int(bpm_override)
    if key_override and str(key_override).strip().lower() != "auto":
        user_overrides["keyscale"] = str(key_override).strip()
    if time_signature_override and str(time_signature_override).strip().lower() != "auto":
        ts_str = str(time_signature_override).strip()
        m_ts = re.match(r"(\d+)", ts_str)
        if m_ts and int(m_ts.group(1)) > 0:
            user_overrides["timesignature"] = int(m_ts.group(1))
    user_lang = _normalize_language_override(language_override)
    if user_lang:
        user_overrides["language"] = user_lang

    # Merged metadata: ABC headers as defaults, explicit user widgets always take precedence.
    merged_meta: dict[str, Any] = {}
    for k in ("bpm", "keyscale", "timesignature"):
        if k in abc_meta:
            merged_meta[k] = abc_meta[k]
    merged_meta.update(user_overrides)

    # Duration == 0 means Auto: match supplied ABC length (+ 2s tail pad), else default 30s.
    eff_duration = float(duration)
    auto_dur_from_abc = False
    if eff_duration <= 0.0:
        if "quarter_notes" in abc_meta and merged_meta.get("bpm"):
            raw_sec = float(abc_meta["quarter_notes"]) * 60.0 / float(merged_meta["bpm"])
            eff_duration = max(1.0, min(600.0, round(raw_sec + 2.0, 2)))
            auto_dur_from_abc = True
        elif "duration_seconds" in abc_meta:
            eff_duration = max(1.0, min(600.0, round(float(abc_meta["duration_seconds"]) + 2.0, 2)))
            auto_dur_from_abc = True
        else:
            eff_duration = 30.0

    # If user supplied an ABC and all 3 core musical fields (BPM/key/meter) are known (and no raw manual plan),
    # construct the plan directly without running the planner LLM (faster & 100% faithful to ABC + overrides).
    if supplied_abc and not plan.strip() and all(k in merged_meta for k in ("bpm", "keyscale", "timesignature")):
        plan_block, meta = build_direct_plan_from_abc(
            caption=caption,
            lyrics=lyrics,
            duration=eff_duration,
            abc_meta=merged_meta,
            language_override=user_lang,
        )
        return plan_block, meta, abc, True, eff_duration

    tokens = clip.tokenize(
        caption,
        lyrics=lyrics,
        duration=eff_duration,
        seed=seed,
        plan=plan,
        use_abc=use_abc,
        abc=abc,
        loop_depth=loop_depth,
    )
    plan_block, meta = te._plan(tokens)

    # Apply metadata overrides BEFORE auto-generating any ABC score so te._abc obeys them too.
    patch = dict(user_overrides) if plan.strip() else dict(merged_meta)
    if auto_dur_from_abc:
        patch["duration"] = eff_duration
    if patch:
        plan_block, meta = apply_metadata_to_plan(plan_block, meta, patch)

    score = abc
    effective_use_abc = bool(use_abc or supplied_abc)
    if effective_use_abc and not score.strip():
        score = te._abc(tokens, plan_block, 8192)
        if not score.strip():
            effective_use_abc = False
    return plan_block, meta, score, effective_use_abc, eff_duration


def _init_layer_caches(config: Any, layers: list[Any], capacity: int, device: torch.device, dtype: torch.dtype, kv_cache_mode: str):
    """Initialize Qwen3.5 hybrid caches with optional forced BF16 exact full-attention KV."""
    from comfy.text_encoders.llama import FixedKVCache
    from comfy.text_encoders.qwen35 import LinearKV, Qwen35
    import comfy_kitchen

    if kv_cache_mode == "auto":
        return Qwen35.init_layer_caches(config, layers, 1, capacity, device, dtype)

    if kv_cache_mode != "bf16_exact":
        raise ValueError(f"Unknown kv_cache_mode: {kv_cache_mode!r}")

    past_key_values = []
    shared_full = None
    tracker = LinearKV.deferred_tracker(device)
    for layer in layers:
        if layer.layer_type == "linear_attention":
            recurrent_state = torch.zeros(
                [1, config.linear_num_value_heads, config.linear_key_head_dim, config.linear_value_head_dim],
                device="meta",
                dtype=torch.float32,
            )
            conv_dim = (
                config.linear_num_key_heads * config.linear_key_head_dim * 2
                + config.linear_num_value_heads * config.linear_value_head_dim
            )
            conv_state = torch.zeros(
                [1, conv_dim, config.conv_kernel_size - 1],
                device="meta",
                dtype=dtype,
            )
            kv = LinearKV(conv_state, recurrent_state, 0, None, None)
            kv.qkv_buf, kv.proj_buf, kv.gates_buf, kv.sumsq_buf = comfy_kitchen.gated_delta_deferred_buffers(
                1, conv_dim, config.linear_num_value_heads, config.linear_num_key_heads, dtype, "meta"
            )
            kv.ctl, kv.ctl_tracker = tracker["ctl"], tracker
            past_key_values.append(kv)
        else:
            if shared_full is None:
                shared_full = FixedKVCache.shared(1, device)
            past_key_values.append(
                FixedKVCache.zeros(
                    1,
                    layer.self_attn.num_kv_heads,
                    capacity,
                    layer.self_attn.head_dim,
                    "meta",
                    dtype,
                    shared_full,
                )
            )
    return past_key_values


class _LMStream:
    """Isolated FlashLM decoding stream with its own KVCacheModel, ModelState, and static decode buffers."""

    def __init__(
        self,
        name: str,
        prefix_ids: list[int],
        limit: int,
        lm: Any,
        layers: list[Any],
        device: torch.device,
        dtype: torch.dtype,
        kv_cache_mode: str,
        *,
        cache_factory=None,
        state_cls=None,
        kv_model_cls=None,
    ):
        self.name = name
        self.prefix_ids = list(prefix_ids)
        max_pos = int(lm.initial_state.num_embeddings)
        self.capacity = min(len(self.prefix_ids) + limit, max_pos)
        if len(self.prefix_ids) >= self.capacity:
            raise ValueError(
                f"Stream {name!r} prefix ({len(self.prefix_ids)} tokens) exceeds FlashLM position table ({max_pos})."
            )
        self.max_new_tokens = self.capacity - len(self.prefix_ids)

        if state_cls is None:
            from comfy.model_state import ModelState
            state_cls = ModelState
        if kv_model_cls is None:
            from comfy.text_encoders.llama import KVCacheModel
            kv_model_cls = KVCacheModel
        if cache_factory is None:
            cache_factory = _init_layer_caches

        self.state = state_cls()
        raw_caches = cache_factory(lm.config, layers, self.capacity, device, dtype, kv_cache_mode)
        self.cache = kv_model_cls(raw_caches).load(self.state, device)
        self.buffers = lm.init_decode_buffers(1, device, dtype, len(layers))
        self.head_input = torch.empty_like(self.buffers[0])
        self.prefill_tokens = torch.tensor([self.prefix_ids], dtype=torch.long, device=device)
        self.released = False

    def step_prefill(self, lm: Any, layers: list[Any], rotary: torch.Tensor) -> torch.Tensor:
        out = lm.step(self.prefill_tokens, layers, self.cache.caches, rotary, self.buffers)
        self.head_input.copy_(out)
        self.prefill_tokens = None  # free prefill tensor
        return self.head_input

    def step_decode(self, lm: Any, token_tensor: torch.Tensor, layers: list[Any], rotary: torch.Tensor) -> torch.Tensor:
        out = lm.step(token_tensor, layers, self.cache.caches, rotary, self.buffers)
        self.head_input.copy_(out)
        return self.head_input

    def release(self) -> None:
        if not self.released:
            self.released = True
            self.state.release()
            self.cache = None
            self.buffers = None
            self.head_input = None


_UNSET = object()


def generate_guided_music_codes(
    lm: Any,
    *,
    primary_prefix_ids: list[int],
    limit: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
    sampler_cfg: MusicalSamplerConfig,
    loop_depth: int = 2,
    kv_cache_mode: str = "auto",
    score_base_prefix_ids: Optional[list[int]] = None,
    style_neg_prefix_ids: Optional[list[int]] = None,
    timeline_b_prefix_ids: Optional[list[int]] = None,
    prefix_codes: Optional[list[int]] = None,
    # Dependency-injection hooks for mock/unit testing without ComfyUI runtime:
    cache_factory=None,
    state_cls=None,
    kv_model_cls=None,
    rope_fn=None,
    prefetch_mod=None,
    mm_mod=None,
    pbar_cls=_UNSET,
) -> tuple[list[int], FrameTelemetry]:
    """Run 1-to-3 aligned FlashLM streams with factored log-prob guidance and musical sampling.

    Returns `(full_music_codes_0_to_32767, telemetry)`.
    If `prefix_codes` is provided, the kept prefix music tokens are appended directly to EVERY
    stream's prefill sequence (so DeltaNet & KV states are mathematically exact!) and prepended
    to the returned `full_music_codes`.
    """
    if rope_fn is None:
        from comfy.text_encoders.llama import rope_matrix
        rope_fn = rope_matrix
    if prefetch_mod is None:
        import comfy.model_prefetch as prefetch_mod
    if mm_mod is None:
        import comfy.model_management as mm_mod
    if pbar_cls is _UNSET:
        import comfy.utils
        pbar_cls = comfy.utils.ProgressBar

    kept_codes = [int(c) for c in (prefix_codes or [])]
    kept_vocab_ids = [MUSIC_START + c for c in kept_codes]
    remaining_limit = max(0, int(limit) - len(kept_codes))
    if remaining_limit <= 0:
        return list(kept_codes[: int(limit)]), FrameTelemetry()

    layers = list(lm.layers[:8]) + list(lm.layers[8:16]) * int(loop_depth) + list(lm.layers[16:])

    streams: list[_LMStream] = []
    primary = _LMStream(
        "primary",
        primary_prefix_ids + kept_vocab_ids,
        remaining_limit,
        lm,
        layers,
        device,
        dtype,
        kv_cache_mode,
        cache_factory=cache_factory,
        state_cls=state_cls,
        kv_model_cls=kv_model_cls,
    )
    streams.append(primary)

    score_stream: Optional[_LMStream] = None
    if score_base_prefix_ids is not None:
        score_stream = _LMStream(
            "score_base",
            score_base_prefix_ids + kept_vocab_ids,
            remaining_limit,
            lm,
            layers,
            device,
            dtype,
            kv_cache_mode,
            cache_factory=cache_factory,
            state_cls=state_cls,
            kv_model_cls=kv_model_cls,
        )
        streams.append(score_stream)

    style_stream: Optional[_LMStream] = None
    if style_neg_prefix_ids is not None:
        style_stream = _LMStream(
            "style_neg",
            style_neg_prefix_ids + kept_vocab_ids,
            remaining_limit,
            lm,
            layers,
            device,
            dtype,
            kv_cache_mode,
            cache_factory=cache_factory,
            state_cls=state_cls,
            kv_model_cls=kv_model_cls,
        )
        streams.append(style_stream)

    timeline_stream: Optional[_LMStream] = None
    if timeline_b_prefix_ids is not None:
        timeline_stream = _LMStream(
            "timeline_b",
            timeline_b_prefix_ids + kept_vocab_ids,
            remaining_limit,
            lm,
            layers,
            device,
            dtype,
            kv_cache_mode,
            cache_factory=cache_factory,
            state_cls=state_cls,
            kv_model_cls=kv_model_cls,
        )
        streams.append(timeline_stream)

    try:
        effective_limit = min(remaining_limit, *(s.max_new_tokens for s in streams))
        max_capacity = max(s.capacity for s in streams)
        positions = torch.arange(max_capacity, device=device)[None]
        rotary = rope_fn(lm.compute_freqs_cis(positions, device))

        reduced_ids = torch.cat(
            (
                torch.tensor(STOPS, dtype=torch.long, device=device),
                torch.arange(MUSIC_START, VOCAB, dtype=torch.long, device=device),
            )
        )
        head = lm.embed_tokens(reduced_ids, out_dtype=dtype)

        generator = torch.Generator(device=device).manual_seed(int(seed) % (2**64))
        tracker = RepetitionTracker(
            vocab_size=reduced_ids.numel(),
            window=sampler_cfg.penalty_window,
            device=device,
        )
        if kept_codes:
            tracker.seed_from_music_codes(kept_codes)

        telemetry = FrameTelemetry()
        generated_codes: list[int] = list(kept_codes)
        token_buf = torch.empty((1, 1), dtype=torch.long, device=device)
        bar = pbar_cls(effective_limit) if pbar_cls is not None else None
        use_graph_scope = hasattr(prefetch_mod, "malloc_graph_enabled") and prefetch_mod.malloc_graph_enabled(device)

        total_song_steps = len(kept_codes) + effective_limit

        for i in range(effective_limit):
            if mm_mod is not None:
                mm_mod.throw_exception_if_processing_interrupted()

            global_step = len(kept_codes) + i

            # Early release optimization: if front-loaded style schedule has permanently decayed to 0,
            # free style_stream immediately to restore 1.0x speed for the remainder of the song.
            if (
                style_stream is not None
                and sampler_cfg.style_schedule.permanently_zero_after(global_step, total_song_steps)
            ):
                style_stream.release()
                style_stream = None

            def run_stream(s: _LMStream, step_idx: int = i) -> torch.Tensor:
                if step_idx == 0:
                    h = s.step_prefill(lm, layers, rotary)
                else:
                    ctx = prefetch_mod.malloc_graph_scope(device) if use_graph_scope else nullcontext()
                    with ctx:
                        h = s.step_decode(lm, token_buf, layers, rotary)
                return F.linear(h, head).flatten().float()

            primary_logits = run_stream(primary)
            score_base_logits = run_stream(score_stream) if score_stream is not None else None
            style_neg_logits = run_stream(style_stream) if style_stream is not None else None
            timeline_b_logits = run_stream(timeline_stream) if timeline_stream is not None else None

            combined_logits, step_metrics = combine_guided_logits(
                primary_logits,
                score_base_logits=score_base_logits,
                style_neg_logits=style_neg_logits,
                timeline_b_logits=timeline_b_logits,
                cfg=sampler_cfg,
                step=global_step,
                total_steps=total_song_steps,
                fps=FRAMES_PER_SECOND,
            )

            reduced_tok, eff_temp, _ = sample_next_music_token(
                combined_logits,
                sampler_cfg,
                tracker,
                generator,
                raw_entropy=step_metrics["raw_entropy"],
                raw_top1_prob=step_metrics["raw_top1_prob"],
                step=global_step,
                fps=FRAMES_PER_SECOND,
                native_logit_offset=step_metrics.get("native_logit_offset", 0.0),
            )

            if bar is not None:
                bar.update(1)

            if reduced_tok < NUM_STOPS:
                # Emitted STOP token (248044 or 248046).
                break

            telemetry.record(
                chosen_reduced_id=reduced_tok,
                primary_logits=primary_logits,
                score_base_logits=score_base_logits,
                style_neg_logits=style_neg_logits,
                raw_entropy=step_metrics["raw_entropy"],
                raw_top1_prob=step_metrics["raw_top1_prob"],
                eff_temp=eff_temp,
            )
            tracker.update(reduced_tok)
            music_code = reduced_tok - NUM_STOPS
            generated_codes.append(music_code)
            token_buf.fill_(MUSIC_START + music_code)

        if not generated_codes:
            raise ValueError("ACE Music Flash ended the music sequence before producing audio codes.")
        return generated_codes, telemetry
    finally:
        if prefetch_mod is not None and hasattr(prefetch_mod, "cleanup_prefetch_queues"):
            prefetch_mod.cleanup_prefetch_queues()
        for s in streams:
            s.release()


def encode_dit_conditioning(
    clip: Any,
    *,
    codes: list[int],
    dit_caption: str,
    lyrics: str,
    meta: dict[str, Any],
    duration: float,
    bpm_override: int = 0,
    key_override: str = "",
    meter_override: str = "",
    language_override: str = "",
) -> list[list[Any]]:
    """Encode prompt + lyrics + frozen `audio_codes` into ComfyUI ACE Flash CONDITIONING.

    Matches `AceMusicFlashTextEncoder.encode_token_weights` lines 368-389 exactly, while
    allowing decoupled DiT captions/lyrics/metas on frozen music tokens.
    """
    import comfy.model_management as mm

    clip.load_model()
    te = clip.cond_stage_model
    tok = clip.tokenizer
    device = torch.device(clip.patcher.load_device)
    te.set_clip_options({"execution_device": device})
    dtype = torch.bfloat16 if mm.should_use_bf16(device) else torch.float32

    words = re.sub(r"\[[^\]]*\]", " ", lyrics).strip()
    if language_override.strip():
        language = language_override.strip()
    else:
        language = str(meta.get("language") or "").split(",")[0].strip() if words else "zxx"
        if words and language.lower() in ("", "unknown", "und", "zxx", "none", "null", "n/a"):
            language = "en"

    caption = dit_caption.strip()
    if not caption or caption.lower() in ("n/a", "none", "null"):
        caption = str(meta.get("caption") or "").strip()

    bpm_val = bpm_override if bpm_override > 0 else (meta.get("bpm") or "N/A")
    key_val = key_override.strip() if key_override.strip() else (meta.get("keyscale") or "N/A")
    raw_meter = meter_override.strip() if meter_override.strip() else str(meta.get("timesignature") or "N/A")
    meter = raw_meter.replace("time signature", "").strip()

    prompt_text = (
        f"# Instruction\n{INSTRUCTION}\n\n# Caption\n{caption}\n\n# Metas\n"
        f"- bpm: {bpm_val}\n- timesignature: {meter}\n- keyscale: {key_val}\n"
        f"- duration: {math.ceil(float(duration))} seconds\n<|endoftext|>\n"
    )
    lyric_text = f"# Languages\n{language}\n\n# Lyric\n{lyrics}<|endoftext|>\n"

    with mm.cuda_device_context(device), torch.inference_mode():
        p_ids = tok.dit.encode(prompt_text, add_special_tokens=False).ids[:512]
        l_ids = tok.dit.encode(lyric_text, add_special_tokens=False).ids[:2048]
        prompt_embeds = te.prompt_encoder(torch.tensor([p_ids], device=device), dtype=dtype)[0]
        lyrics_embeds = te.lyrics_encoder(torch.tensor([l_ids], device=device), dtype=dtype)[0]

    pooled_dict = {
        "pooled_output": None,
        "lyrics": lyrics_embeds,
        "audio_codes": torch.tensor([codes], dtype=torch.long),
    }
    return [[prompt_embeds, pooled_dict]]


def run_guided_generation_pipeline(
    clip: Any,
    *,
    caption: str,
    lyrics: str,
    duration: float,
    seed: int,
    plan: str,
    use_abc: bool,
    abc: str,
    loop_depth: int,
    kv_cache_mode: str,
    sampler_cfg: MusicalSamplerConfig,
    score_contrast_mode: str = "none",  # none | full_vs_no_abc | full_vs_chords_only
    negative_caption: str = "",
    timeline_caption_b: str = "",
    dit_caption_override: str = "",
    negative_dit_caption: str = "",
    bpm_override: int = 0,
    key_override: str = "Auto",
    time_signature_override: str = "Auto",
    language_override: str = "Auto",
    prefix_codes: Optional[list[int]] = None,
    parent_bundle_sha256: Optional[str] = None,
) -> tuple[list[list[Any]], list[list[Any]], float, dict[str, Any]]:
    """Full guided LM + DiT conditioning pipeline returning (pos_cond, neg_cond, seconds, token_bundle)."""
    import comfy.model_management as mm

    clip.load_model()
    te = clip.cond_stage_model
    tok = clip.tokenizer
    device = torch.device(clip.patcher.load_device)
    te.set_clip_options({"execution_device": device})
    dtype = torch.bfloat16 if mm.should_use_bf16(device) else torch.float32

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    tic = time.perf_counter()

    with mm.cuda_device_context(device), torch.inference_mode():
        plan_block, meta, score, effective_use_abc, eff_duration = resolve_plan_and_score(
            clip,
            caption=caption,
            lyrics=lyrics,
            duration=duration,
            seed=seed,
            plan=plan,
            use_abc=use_abc,
            abc=abc,
            loop_depth=loop_depth,
            bpm_override=bpm_override,
            key_override=key_override,
            time_signature_override=time_signature_override,
            language_override=language_override,
        )

        primary_text = build_music_prefix_text(
            caption=caption,
            lyrics=lyrics,
            plan_block=plan_block,
            use_abc=effective_use_abc,
            abc=score,
        )
        primary_ids = tok.lm.encode(primary_text, add_special_tokens=False).ids

        # Optional Score-Ablated Stream (for continuous Score Adherence Guidance)
        score_base_ids: Optional[list[int]] = None
        active_score_mode = "none"
        if (
            effective_use_abc
            and score.strip()
            and score_contrast_mode != "none"
            and abs(sampler_cfg.score_guidance_scale - 1.0) > 1e-6
        ):
            if score_contrast_mode == "full_vs_no_abc":
                base_text = build_music_prefix_text(
                    caption=caption,
                    lyrics=lyrics,
                    plan_block=plan_block,
                    use_abc=False,
                    abc="",
                )
                score_base_ids = tok.lm.encode(base_text, add_special_tokens=False).ids
                active_score_mode = "full_vs_no_abc"
            elif score_contrast_mode == "full_vs_chords_only":
                try:
                    chords_abc = strip_melody_keep_chords(score, clear_ins=True)
                    base_text = build_music_prefix_text(
                        caption=caption,
                        lyrics=lyrics,
                        plan_block=plan_block,
                        use_abc=True,
                        abc=chords_abc,
                    )
                    score_base_ids = tok.lm.encode(base_text, add_special_tokens=False).ids
                    active_score_mode = "full_vs_chords_only"
                except ValueError as exc:
                    print(
                        f"[ACE Token Lab] Could not strip melody for melody-only score contrast ({exc}); "
                        "falling back to full_vs_no_abc."
                    )
                    base_text = build_music_prefix_text(
                        caption=caption,
                        lyrics=lyrics,
                        plan_block=plan_block,
                        use_abc=False,
                        abc="",
                    )
                    score_base_ids = tok.lm.encode(base_text, add_special_tokens=False).ids
                    active_score_mode = "full_vs_no_abc (fallback)"
            else:
                raise ValueError(f"Unknown score_contrast_mode: {score_contrast_mode!r}")

        # Optional Negative-Style Stream (Contrastive Style / Anti-Generic Performance Guidance)
        style_neg_ids: Optional[list[int]] = None
        if abs(sampler_cfg.style_guidance_scale) > 1e-6:
            neg_cap = negative_caption.strip()
            neg_plan = rewrite_plan_caption(plan_block, neg_cap)
            neg_text = build_music_prefix_text(
                caption=neg_cap,
                lyrics=lyrics,
                plan_block=neg_plan,
                use_abc=effective_use_abc,
                abc=score,
            )
            style_neg_ids = tok.lm.encode(neg_text, add_special_tokens=False).ids

        # Optional Timeline Section-B Caption Stream
        timeline_b_ids: Optional[list[int]] = None
        if timeline_caption_b.strip() and sampler_cfg.timeline_mix_schedule is not None:
            b_cap = timeline_caption_b.strip()
            b_plan = rewrite_plan_caption(plan_block, b_cap)
            b_text = build_music_prefix_text(
                caption=b_cap,
                lyrics=lyrics,
                plan_block=b_plan,
                use_abc=effective_use_abc,
                abc=score,
            )
            timeline_b_ids = tok.lm.encode(b_text, add_special_tokens=False).ids

        limit = max(1, math.floor(float(eff_duration) * FRAMES_PER_SECOND))
        codes, telemetry = generate_guided_music_codes(
            te.lm,
            primary_prefix_ids=primary_ids,
            limit=limit,
            seed=int(seed) + 1,  # matches ace_music_flash.py:365 (`tokens["seed"] + 1`)!
            device=device,
            dtype=dtype,
            sampler_cfg=sampler_cfg,
            loop_depth=loop_depth,
            kv_cache_mode=kv_cache_mode,
            score_base_prefix_ids=score_base_ids,
            style_neg_prefix_ids=style_neg_ids,
            timeline_b_prefix_ids=timeline_b_ids,
            prefix_codes=prefix_codes,
        )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    else:
        peak_vram_mb = None
    runtime_sec = time.perf_counter() - tic

    eff_lang = _normalize_language_override(language_override)
    eff_dit_caption = dit_caption_override.strip() or str(meta.get("caption") or caption)
    pos_cond = encode_dit_conditioning(
        clip,
        codes=codes,
        dit_caption=eff_dit_caption,
        lyrics=lyrics,
        meta=meta,
        duration=eff_duration,
        language_override=eff_lang,
    )
    neg_dit_cap = negative_dit_caption.strip() or negative_caption.strip()
    neg_cond = encode_dit_conditioning(
        clip,
        codes=codes,
        dit_caption=neg_dit_cap,
        lyrics=lyrics,
        meta=meta,
        duration=eff_duration,
        language_override=eff_lang,
    )

    cfg_dict = asdict(sampler_cfg)
    cfg_dict["score_contrast_mode"] = active_score_mode
    cfg_dict["style_schedule_mode"] = sampler_cfg.style_schedule.mode
    cfg_dict["negative_caption"] = negative_caption.strip()
    cfg_dict["timeline_caption_b"] = timeline_caption_b.strip()

    bundle = make_token_bundle(
        codes=codes,
        lm_caption=caption,
        dit_caption=eff_dit_caption,
        lyrics=lyrics,
        plan=plan_block,
        meta=meta,
        abc=score,
        use_abc=effective_use_abc,
        requested_duration=eff_duration,
        seed=seed,
        loop_depth=loop_depth,
        kv_cache_mode=kv_cache_mode,
        sampler_config=cfg_dict,
        telemetry_summary=telemetry.summarize(codes),
        telemetry_series=telemetry.to_dict(),
        runtime_seconds=runtime_sec,
        peak_vram_mb=peak_vram_mb,
        parent_bundle_sha256=parent_bundle_sha256,
        prefix_frames_kept=len(prefix_codes or []),
    )
    actual_seconds = len(codes) / float(FRAMES_PER_SECOND)
    return pos_cond, neg_cond, actual_seconds, bundle
