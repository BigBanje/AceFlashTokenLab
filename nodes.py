"""ComfyUI custom nodes for ACE Flash Token Lab.

Clean, shareable node suite designed to coexist alongside ACEFlashStudio and
ACEFlashSamplerLab without modifying any core ComfyUI files.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from .abc_arranger import (
    HARMONY_MODES,
    INS_ARRANGEMENT_MODES,
    MELODY_SKELETON_MODES,
    SCORE_TREATMENT_MODES,
    arrange_abc,
    extract_abc_metadata,
    treat_abc_score,
)
from .flash_engine import encode_dit_conditioning, run_guided_generation_pipeline
from .sampler_core import (
    FRAMES_PER_SECOND,
    GuidanceScheduleConfig,
    MusicalSamplerConfig,
)
from .token_bundle import (
    format_diagnostics,
    load_bundle_json,
    save_bundle_json,
    slice_prefix_codes,
    validate_token_bundle,
)

CATEGORY = "audio/ACE Flash Token Lab"
DEFAULT_NEG_CAPTION = ""

SAMPLER_PRESETS: dict[str, dict[str, Any]] = {
    "Clean & Expressive (Recommended)": dict(
        repetition_mode="additive_capped",
        repetition_penalty=1.2,
        penalty_window=50,
        presence_penalty=0.25,
        frequency_penalty=0.12,
        sustain_protect_prob=0.65,
        temperature=1.0,
        adaptive_temp=True,
        temp_min=0.82,
        temp_max=1.15,
        min_p=0.05,
        top_k=100,
        top_p=0.95,
    ),
    "Clean & Steady": dict(
        repetition_mode="additive_capped",
        repetition_penalty=1.2,
        penalty_window=50,
        presence_penalty=0.25,
        frequency_penalty=0.12,
        sustain_protect_prob=0.65,
        temperature=0.88,
        adaptive_temp=False,
        temp_min=0.80,
        temp_max=1.05,
        min_p=0.06,
        top_k=100,
        top_p=0.92,
    ),
    "Expressive & Bold": dict(
        repetition_mode="motif_safe_antistall",
        repetition_penalty=1.2,
        penalty_window=50,
        presence_penalty=0.20,
        frequency_penalty=0.10,
        sustain_protect_prob=0.65,
        temperature=1.05,
        adaptive_temp=True,
        temp_min=0.90,
        temp_max=1.22,
        min_p=0.04,
        top_k=120,
        top_p=0.95,
    ),
    "Native ComfyUI": dict(
        repetition_mode="native_exp",
        repetition_penalty=1.2,
        penalty_window=50,
        presence_penalty=0.25,
        frequency_penalty=0.12,
        sustain_protect_prob=0.65,
        temperature=1.0,
        adaptive_temp=False,
        temp_min=0.80,
        temp_max=1.15,
        min_p=0.0,
        top_k=100,
        top_p=0.95,
    ),
}

SCORE_MODE_MAP = {
    "Melody only (lock chords)": "full_vs_chords_only",
    "Full score": "full_vs_no_abc",
}

KEY_OPTIONS = (
    "Auto",
    "C major",
    "C minor",
    "C# major",
    "C# minor",
    "Db major",
    "Db minor",
    "D major",
    "D minor",
    "Eb major",
    "Eb minor",
    "E major",
    "E minor",
    "F major",
    "F minor",
    "F# major",
    "F# minor",
    "Gb major",
    "Gb minor",
    "G major",
    "G minor",
    "Ab major",
    "Ab minor",
    "A major",
    "A minor",
    "Bb major",
    "Bb minor",
    "B major",
    "B minor",
)

TIME_SIG_OPTIONS = (
    "Auto",
    "4/4",
    "3/4",
    "6/8",
    "2/4",
    "5/4",
    "7/8",
    "12/8",
)

LANGUAGE_OPTIONS = (
    "Auto",
    "en",
    "es",
    "fr",
    "de",
    "it",
    "pt",
    "ja",
    "ko",
    "zh",
    "ru",
    "hi",
    "ar",
    "zxx (Instrumental)",
)


class ACEFlashGuidedGenerator:
    """Clean, shareable guided music-token generator for ACE Music V1 Flash."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "caption": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "dynamicPrompts": False,
                        "tooltip": "Describe the genre, instruments, vocal voice/character, and mix you want.",
                    },
                ),
                "negative_caption": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": DEFAULT_NEG_CAPTION,
                        "dynamicPrompts": False,
                        "tooltip": "Optional traits to push away from (e.g. harsh mix, heavy reverb, generic genre clichés). Leave blank to simply boost adherence to caption.",
                    },
                ),
                "lyrics": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "dynamicPrompts": False,
                        "tooltip": "Lyrics with [Section] tags. Leave blank for instrumental.",
                    },
                ),
                "duration": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 600.0,
                        "step": 0.5,
                        "tooltip": "Song length in seconds. 0 = Auto (matches your uploaded .abc length, or defaults to 30 s with no .abc).",
                    },
                ),
                "bpm": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 300,
                        "step": 1,
                        "tooltip": "Tempo in BPM. 0 = Auto (imports from uploaded .abc, or lets ACE choose).",
                    },
                ),
                "key": (
                    list(KEY_OPTIONS),
                    {
                        "default": "Auto",
                        "tooltip": "Musical key. Auto imports from uploaded .abc, or lets ACE choose.",
                    },
                ),
                "time_signature": (
                    list(TIME_SIG_OPTIONS),
                    {
                        "default": "Auto",
                        "tooltip": "Time signature. Auto imports from uploaded .abc, or lets ACE choose.",
                    },
                ),
                "language": (
                    list(LANGUAGE_OPTIONS),
                    {
                        "default": "Auto",
                        "tooltip": "Vocal language. Auto detects from lyrics (or instrumental when lyrics are blank).",
                    },
                ),
                "seed": (
                    "INT",
                    {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True},
                ),
                "style_strength": (
                    "FLOAT",
                    {
                        "default": 1.2,
                        "min": 0.0,
                        "max": 2.5,
                        "step": 0.05,
                        "tooltip": "How strongly to steer toward caption (and away from negative_caption, if provided). 0 = off; 1.0–1.6 = sweet spot; >2.0 can sound strained.",
                    },
                ),
                "score_adherence": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "How closely to follow the ABC score. 1.0 = normal (fastest); 0.4–0.7 = loose inspiration; 1.2–1.5 = tighter lock.",
                    },
                ),
                "score_adherence_mode": (
                    list(SCORE_MODE_MAP.keys()),
                    {
                        "default": "Melody only (lock chords)",
                        "tooltip": "Melody only keeps your chords and bars fixed while loosening/tightening melody. Full score loosens/tightens everything.",
                    },
                ),
                "sampler_preset": (
                    list(SAMPLER_PRESETS.keys()),
                    {
                        "default": "Clean & Expressive (Recommended)",
                        "tooltip": "Controls vocal clarity, quiet-passage cleanliness, and expressive phrasing.",
                    },
                ),
                "use_abc": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Use an ABC score. If enabled and abc is empty, ACE writes one automatically.",
                    },
                ),
            },
            "optional": {
                "abc": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "dynamicPrompts": False,
                        "tooltip": "Optional pasted or wired ABC score.",
                    },
                ),
                "plan": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "dynamicPrompts": False,
                        "tooltip": "Optional YAML plan (bpm, keyscale, timesignature, etc.). Leave blank to auto-generate.",
                    },
                ),
                "advanced_options": (
                    "ACE_ADVANCED_OPTIONS",
                    {"tooltip": "Optional: connect ACE Flash · Advanced Options for expert overrides."},
                ),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "FLOAT", "ACE_TOKEN_BUNDLE", "STRING")
    RETURN_NAMES = ("positive", "negative_aligned", "seconds", "token_bundle", "diagnostics")
    FUNCTION = "generate"
    CATEGORY = CATEGORY

    def generate(
        self,
        clip,
        caption,
        negative_caption,
        lyrics,
        duration,
        bpm,
        key,
        time_signature,
        language,
        seed,
        style_strength,
        score_adherence,
        score_adherence_mode,
        sampler_preset,
        use_abc,
        abc="",
        plan="",
        advanced_options=None,
    ):
        adv = dict(advanced_options or {})
        preset_cfg = dict(SAMPLER_PRESETS[sampler_preset])
        if adv.get("override_sampler"):
            for key in (
                "repetition_mode",
                "repetition_penalty",
                "penalty_window",
                "presence_penalty",
                "frequency_penalty",
                "sustain_protect_prob",
                "temperature",
                "adaptive_temp",
                "temp_min",
                "temp_max",
                "min_p",
                "top_k",
                "top_p",
            ):
                if key in adv:
                    preset_cfg[key] = adv[key]

        style_sched = GuidanceScheduleConfig(
            mode=adv.get("style_schedule", "constant"),
            onset_seconds=float(adv.get("style_onset_seconds", 6.0)),
            decay_end_seconds=float(adv.get("style_decay_end_seconds", 14.0)),
            floor_ratio=float(adv.get("style_floor_ratio", 0.25)),
        )

        timeline_b = str(adv.get("timeline_caption_b", "") or "")
        timeline_sched = (
            GuidanceScheduleConfig(
                mode="section_ramp",
                ramp_start_seconds=float(adv.get("timeline_ramp_start", 12.0)),
                ramp_end_seconds=float(adv.get("timeline_ramp_end", 20.0)),
            )
            if timeline_b.strip()
            else None
        )

        apc_beta = float(adv.get("apc_beta", 0.05))
        sampler_cfg = MusicalSamplerConfig(
            temperature=float(preset_cfg["temperature"]),
            adaptive_temp=bool(preset_cfg["adaptive_temp"]),
            temp_min=float(preset_cfg["temp_min"]),
            temp_max=float(preset_cfg["temp_max"]),
            top_k=int(preset_cfg["top_k"]),
            top_p=float(preset_cfg["top_p"]),
            min_p=float(preset_cfg["min_p"]),
            repetition_mode=str(preset_cfg["repetition_mode"]),
            penalty_window=int(preset_cfg["penalty_window"]),
            repetition_penalty=float(preset_cfg["repetition_penalty"]),
            presence_penalty=float(preset_cfg["presence_penalty"]),
            frequency_penalty=float(preset_cfg["frequency_penalty"]),
            sustain_protect_prob=float(preset_cfg["sustain_protect_prob"]),
            score_guidance_scale=float(score_adherence),
            score_apc_beta=min(apc_beta, 0.02),
            style_guidance_scale=float(style_strength),
            style_apc_beta=apc_beta,
            style_schedule=style_sched,
            timeline_mix_schedule=timeline_sched,
        )

        score_contrast_mode = SCORE_MODE_MAP.get(score_adherence_mode, "full_vs_chords_only")
        if abs(float(score_adherence) - 1.0) <= 1e-6:
            score_contrast_mode = "none"

        prefix_codes = None
        parent_sha = None
        prefix_bundle = adv.get("prefix_bundle")
        prefix_keep_seconds = float(adv.get("prefix_keep_seconds", 0.0))
        if prefix_bundle is not None and prefix_keep_seconds > 0.0:
            prefix_codes, _ = slice_prefix_codes(prefix_bundle, prefix_keep_seconds)
            parent_sha = prefix_bundle.get("codes_sha256")

        pos_cond, neg_cond, seconds, bundle = run_guided_generation_pipeline(
            clip,
            caption=caption,
            lyrics=lyrics,
            duration=duration,
            seed=seed,
            plan=plan,
            use_abc=use_abc,
            abc=abc,
            loop_depth=int(adv.get("loop_depth", 2)),
            kv_cache_mode=str(adv.get("kv_cache_mode", "auto")),
            sampler_cfg=sampler_cfg,
            score_contrast_mode=score_contrast_mode,
            negative_caption=negative_caption,
            timeline_caption_b=timeline_b,
            dit_caption_override=str(adv.get("dit_caption_override", "") or ""),
            bpm_override=int(bpm),
            key_override=str(key),
            time_signature_override=str(time_signature),
            language_override=str(language),
            prefix_codes=prefix_codes,
            parent_bundle_sha256=parent_sha,
        )
        diag = format_diagnostics(bundle)
        print("[ACE Token Lab]\n" + diag)
        return pos_cond, neg_cond, seconds, bundle, diag


class ACEFlashAdvancedOptions:
    """Optional expert settings plug-in for ACE Flash · Guided Music Generator."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "style_schedule": (["constant", "front_loaded", "cosine_decay"], {"default": "constant"}),
                "style_onset_seconds": ("FLOAT", {"default": 6.0, "min": 0.0, "max": 120.0, "step": 0.5}),
                "style_decay_end_seconds": ("FLOAT", {"default": 14.0, "min": 0.0, "max": 240.0, "step": 0.5}),
                "style_floor_ratio": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.05}),
                "apc_beta": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 0.5, "step": 0.01}),
                "dit_caption_override": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "dynamicPrompts": False,
                        "tooltip": "Optional separate mix/recording caption sent only to the DiT audio renderer.",
                    },
                ),
                "timeline_caption_b": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "dynamicPrompts": False,
                        "tooltip": "Optional section-B caption to crossfade into over time.",
                    },
                ),
                "timeline_ramp_start": ("FLOAT", {"default": 12.0, "min": 0.0, "max": 600.0, "step": 0.5}),
                "timeline_ramp_end": ("FLOAT", {"default": 20.0, "min": 0.0, "max": 600.0, "step": 0.5}),
                "loop_depth": ("INT", {"default": 2, "min": 1, "max": 8}),
                "kv_cache_mode": (["auto", "bf16_exact"], {"default": "auto"}),
                "override_sampler": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Turn on to replace the main node's sampler_preset with the manual settings below.",
                    },
                ),
                "repetition_mode": (["additive_capped", "motif_safe_antistall", "native_exp", "none"], {"default": "additive_capped"}),
                "repetition_penalty": ("FLOAT", {"default": 1.2, "min": 1.0, "max": 2.0, "step": 0.01}),
                "penalty_window": ("INT", {"default": 50, "min": 0, "max": 200}),
                "presence_penalty": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 3.0, "step": 0.05}),
                "frequency_penalty": ("FLOAT", {"default": 0.12, "min": 0.0, "max": 1.5, "step": 0.02}),
                "sustain_protect_prob": ("FLOAT", {"default": 0.65, "min": 0.0, "max": 1.0, "step": 0.05}),
                "temperature": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "adaptive_temp": ("BOOLEAN", {"default": True}),
                "temp_min": ("FLOAT", {"default": 0.82, "min": 0.1, "max": 1.5, "step": 0.05}),
                "temp_max": ("FLOAT", {"default": 1.15, "min": 0.5, "max": 2.0, "step": 0.05}),
                "min_p": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 0.5, "step": 0.01}),
                "top_k": ("INT", {"default": 100, "min": 0, "max": 2000}),
                "top_p": ("FLOAT", {"default": 0.95, "min": 0.05, "max": 1.0, "step": 0.01}),
            },
            "optional": {
                "prefix_bundle": ("ACE_TOKEN_BUNDLE",),
                "prefix_keep_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 600.0, "step": 0.04}),
            },
        }

    RETURN_TYPES = ("ACE_ADVANCED_OPTIONS",)
    RETURN_NAMES = ("advanced_options",)
    FUNCTION = "build"
    CATEGORY = CATEGORY

    def build(self, **kwargs):
        return (dict(kwargs),)


class ACEFlashGuidedTokenGenerator:
    """Legacy full-controls node kept for backward compatibility with earlier test workflows."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "caption": ("STRING", {"multiline": True, "default": "", "dynamicPrompts": False}),
                "lyrics": ("STRING", {"multiline": True, "default": "", "dynamicPrompts": False}),
                "duration": ("FLOAT", {"default": 30.0, "min": 1.0, "max": 600.0, "step": 0.04}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True}),
                "use_abc": ("BOOLEAN", {"default": True}),
                "abc": ("STRING", {"multiline": True, "default": "", "dynamicPrompts": False}),
                "plan": ("STRING", {"multiline": True, "default": "", "dynamicPrompts": False}),
                "score_contrast_mode": (["none", "full_vs_no_abc", "full_vs_chords_only"], {"default": "none"}),
                "score_guidance_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.5, "step": 0.05}),
                "style_guidance_scale": ("FLOAT", {"default": 1.2, "min": 0.0, "max": 2.5, "step": 0.05}),
                "negative_caption": ("STRING", {"multiline": True, "default": DEFAULT_NEG_CAPTION, "dynamicPrompts": False}),
                "style_schedule": (["constant", "front_loaded", "cosine_decay"], {"default": "constant"}),
                "style_onset_seconds": ("FLOAT", {"default": 6.0, "min": 0.0, "max": 120.0, "step": 0.5}),
                "style_decay_end_seconds": ("FLOAT", {"default": 14.0, "min": 0.0, "max": 240.0, "step": 0.5}),
                "style_floor_ratio": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.05}),
                "apc_beta": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 0.5, "step": 0.01}),
                "repetition_mode": (["additive_capped", "motif_safe_antistall", "native_exp", "none"], {"default": "additive_capped"}),
                "repetition_penalty": ("FLOAT", {"default": 1.2, "min": 1.0, "max": 2.0, "step": 0.01}),
                "penalty_window": ("INT", {"default": 50, "min": 0, "max": 200}),
                "presence_penalty": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 3.0, "step": 0.05}),
                "frequency_penalty": ("FLOAT", {"default": 0.12, "min": 0.0, "max": 1.5, "step": 0.02}),
                "sustain_protect_prob": ("FLOAT", {"default": 0.65, "min": 0.0, "max": 1.0, "step": 0.05}),
                "temperature": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "adaptive_temp": ("BOOLEAN", {"default": True}),
                "temp_min": ("FLOAT", {"default": 0.82, "min": 0.1, "max": 1.5, "step": 0.05}),
                "temp_max": ("FLOAT", {"default": 1.15, "min": 0.5, "max": 2.0, "step": 0.05}),
                "min_p": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 0.5, "step": 0.01}),
                "top_k": ("INT", {"default": 100, "min": 0, "max": 2000}),
                "top_p": ("FLOAT", {"default": 0.95, "min": 0.05, "max": 1.0, "step": 0.01}),
                "loop_depth": ("INT", {"default": 2, "min": 1, "max": 8}),
                "kv_cache_mode": (["auto", "bf16_exact"], {"default": "auto"}),
            },
            "optional": {
                "timeline_caption_b": ("STRING", {"multiline": True, "default": "", "dynamicPrompts": False}),
                "timeline_ramp_start": ("FLOAT", {"default": 12.0, "min": 0.0, "max": 600.0, "step": 0.5}),
                "timeline_ramp_end": ("FLOAT", {"default": 20.0, "min": 0.0, "max": 600.0, "step": 0.5}),
                "dit_caption_override": ("STRING", {"multiline": True, "default": "", "dynamicPrompts": False}),
                "prefix_bundle": ("ACE_TOKEN_BUNDLE",),
                "prefix_keep_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 600.0, "step": 0.04}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "FLOAT", "ACE_TOKEN_BUNDLE", "STRING")
    RETURN_NAMES = ("positive", "negative_aligned", "seconds", "token_bundle", "diagnostics")
    FUNCTION = "generate"
    CATEGORY = CATEGORY + "/Legacy"

    def generate(
        self,
        clip,
        caption,
        lyrics,
        duration,
        seed,
        use_abc,
        abc,
        plan,
        score_contrast_mode,
        score_guidance_scale,
        style_guidance_scale,
        negative_caption,
        style_schedule,
        style_onset_seconds,
        style_decay_end_seconds,
        style_floor_ratio,
        apc_beta,
        repetition_mode,
        repetition_penalty,
        penalty_window,
        presence_penalty,
        frequency_penalty,
        sustain_protect_prob,
        temperature,
        adaptive_temp,
        temp_min,
        temp_max,
        min_p,
        top_k,
        top_p,
        loop_depth,
        kv_cache_mode,
        timeline_caption_b="",
        timeline_ramp_start=12.0,
        timeline_ramp_end=20.0,
        dit_caption_override="",
        prefix_bundle=None,
        prefix_keep_seconds=0.0,
    ):
        style_sched = GuidanceScheduleConfig(
            mode=style_schedule,
            onset_seconds=style_onset_seconds,
            decay_end_seconds=style_decay_end_seconds,
            floor_ratio=style_floor_ratio,
        )
        timeline_sched = (
            GuidanceScheduleConfig(
                mode="section_ramp",
                ramp_start_seconds=timeline_ramp_start,
                ramp_end_seconds=timeline_ramp_end,
            )
            if timeline_caption_b.strip()
            else None
        )
        sampler_cfg = MusicalSamplerConfig(
            temperature=temperature,
            adaptive_temp=adaptive_temp,
            temp_min=temp_min,
            temp_max=temp_max,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            repetition_mode=repetition_mode,
            penalty_window=penalty_window,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            sustain_protect_prob=sustain_protect_prob,
            score_guidance_scale=score_guidance_scale,
            score_apc_beta=min(apc_beta, 0.02),
            style_guidance_scale=style_guidance_scale,
            style_apc_beta=apc_beta,
            style_schedule=style_sched,
            timeline_mix_schedule=timeline_sched,
        )

        prefix_codes = None
        parent_sha = None
        if prefix_bundle is not None and prefix_keep_seconds > 0.0:
            prefix_codes, _ = slice_prefix_codes(prefix_bundle, prefix_keep_seconds)
            parent_sha = prefix_bundle.get("codes_sha256")

        pos_cond, neg_cond, seconds, bundle = run_guided_generation_pipeline(
            clip,
            caption=caption,
            lyrics=lyrics,
            duration=duration,
            seed=seed,
            plan=plan,
            use_abc=use_abc,
            abc=abc,
            loop_depth=loop_depth,
            kv_cache_mode=kv_cache_mode,
            sampler_cfg=sampler_cfg,
            score_contrast_mode=score_contrast_mode,
            negative_caption=negative_caption,
            timeline_caption_b=timeline_caption_b,
            dit_caption_override=dit_caption_override,
            prefix_codes=prefix_codes,
            parent_bundle_sha256=parent_sha,
        )
        diag = format_diagnostics(bundle)
        print("[ACE Token Lab]\n" + diag)
        return pos_cond, neg_cond, seconds, bundle, diag


class ACEFlashSaveTokenBundle:
    """Save exact 25 Hz music tokens, prompts, ABC, and telemetry to ComfyUI/output/ace_tokens/."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "token_bundle": ("ACE_TOKEN_BUNDLE",),
                "filename_prefix": ("STRING", {"default": "ace_tokens/take", "dynamicPrompts": False}),
                "include_frame_telemetry": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("saved_path",)
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    def save(self, token_bundle, filename_prefix, include_frame_telemetry):
        import folder_paths

        validate_token_bundle(token_bundle)
        prefix = filename_prefix.strip().replace("\\", "/") or "ace_tokens/take"
        if prefix.lower().endswith(".acetok.json"):
            prefix = prefix[:-12]
        elif prefix.lower().endswith(".json"):
            prefix = prefix[:-5]
        parts = prefix.split("/")
        if any(not p or p in (".", "..") or re.search(r'[<>:"|?*\x00-\x1f]', p) for p in parts):
            raise ValueError("Enter a safe relative filename prefix inside ComfyUI/output.")
        root = Path(folder_paths.get_output_directory()).resolve()
        folder = root.joinpath(*parts[:-1]).resolve()
        if not folder.is_relative_to(root):
            raise ValueError("Destination must remain inside ComfyUI/output.")
        folder.mkdir(parents=True, exist_ok=True)
        counter = 1
        while True:
            path = folder / f"{parts[-1]}_{counter:05d}.acetok.json"
            if not path.exists():
                break
            counter += 1
        save_bundle_json(token_bundle, path, include_series=include_frame_telemetry)
        rel = path.relative_to(root).as_posix()
        print(f"[ACE Token Lab] Saved token bundle: {path}")
        return {"ui": {"text": [rel]}, "result": (rel,)}


class ACEFlashLoadTokenBundle:
    """Load a saved `.acetok.json` token bundle with SHA-256 verification."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "bundle_path": (
                    "STRING",
                    {
                        "default": "ace_tokens/take_00001.acetok.json",
                        "dynamicPrompts": False,
                        "tooltip": "Relative path under ComfyUI/output (e.g. ace_tokens/take_00001.acetok.json).",
                    },
                ),
            }
        }

    RETURN_TYPES = ("ACE_TOKEN_BUNDLE", "FLOAT", "STRING", "STRING")
    RETURN_NAMES = ("token_bundle", "seconds", "abc", "diagnostics")
    FUNCTION = "load"
    CATEGORY = CATEGORY

    def load(self, bundle_path):
        import folder_paths

        root = Path(folder_paths.get_output_directory()).resolve()
        raw = Path(bundle_path.strip())
        path = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Token bundle path must stay inside ComfyUI/output.")
        bundle = load_bundle_json(path)
        seconds = len(bundle["audio_codes"]) / float(FRAMES_PER_SECOND)
        return bundle, seconds, bundle.get("abc", ""), format_diagnostics(bundle)


class ACEFlashReconditionTokens:
    """Re-render exact saved music tokens with a new mix/recording caption or DiT CFG."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "token_bundle": ("ACE_TOKEN_BUNDLE",),
                "dit_caption_override": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "dynamicPrompts": False,
                        "tooltip": "Optional new mix/timbre caption for re-rendering these exact music tokens.",
                    },
                ),
                "negative_dit_caption": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": DEFAULT_NEG_CAPTION,
                        "dynamicPrompts": False,
                        "tooltip": "Negative caption aligned to the same music tokens (used if KSampler cfg > 1.0).",
                    },
                ),
                "lyrics_override": ("STRING", {"multiline": True, "default": "", "dynamicPrompts": False}),
                "bpm_override": ("INT", {"default": 0, "min": 0, "max": 300}),
                "key_override": ("STRING", {"default": "", "dynamicPrompts": False}),
                "meter_override": ("STRING", {"default": "", "dynamicPrompts": False}),
            }
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "FLOAT", "STRING")
    RETURN_NAMES = ("positive", "negative_aligned", "seconds", "diagnostics")
    FUNCTION = "recondition"
    CATEGORY = CATEGORY

    def recondition(
        self,
        clip,
        token_bundle,
        dit_caption_override,
        negative_dit_caption,
        lyrics_override,
        bpm_override,
        key_override,
        meter_override,
    ):
        bundle = validate_token_bundle(token_bundle)
        codes = bundle["audio_codes"]
        dit_cap = dit_caption_override.strip() or bundle.get("dit_caption") or bundle.get("lm_caption", "")
        lyrics = lyrics_override if lyrics_override.strip() else bundle.get("lyrics", "")
        meta = bundle.get("meta") or {}
        dur = float(bundle.get("requested_duration", len(codes) / float(FRAMES_PER_SECOND)))

        pos = encode_dit_conditioning(
            clip,
            codes=codes,
            dit_caption=dit_cap,
            lyrics=lyrics,
            meta=meta,
            duration=dur,
            bpm_override=bpm_override,
            key_override=key_override,
            meter_override=meter_override,
        )
        neg = encode_dit_conditioning(
            clip,
            codes=codes,
            dit_caption=negative_dit_caption.strip(),
            lyrics=lyrics,
            meta=meta,
            duration=dur,
            bpm_override=bpm_override,
            key_override=key_override,
            meter_override=meter_override,
        )
        seconds = len(codes) / float(FRAMES_PER_SECOND)
        diag = (
            f"Reconditioned frozen codes ({len(codes)} frames, {seconds:.2f} s, sha={bundle['codes_sha256'][:16]}...)\n"
            f"DiT positive caption: {dit_cap[:120]}\n"
            f"DiT negative caption: {negative_dit_caption.strip()[:120] or '(empty)'}"
        )
        return pos, neg, seconds, diag


class ACEFlashCreativeABCArranger:
    """Reharmonize, simplify melodies, add instrumental counterlines, and transpose ACE ABC scores."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "abc": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "dynamicPrompts": False,
                        "tooltip": "Paste an ACE/SheetSage2 ABC score or connect one from an upstream node.",
                    },
                ),
                "harmony_mode": (
                    list(HARMONY_MODES),
                    {
                        "default": "preserve",
                        "tooltip": "Upgrade flat chords with slash-bass voice leading, jazz extensions, turnarounds, or borrowed chords.",
                    },
                ),
                "melody_skeleton": (
                    list(MELODY_SKELETON_MODES),
                    {
                        "default": "full",
                        "tooltip": "Keep the full melody, simplify to anchor notes for looser covers, or strip down to chords only.",
                    },
                ),
                "ins_arrangement": (
                    list(INS_ARRANGEMENT_MODES),
                    {
                        "default": "preserve",
                        "tooltip": "Keep instrumental voice, move vocal to instrumental, or add countermelody / arpeggiated bass.",
                    },
                ),
                "transpose_semitones": ("INT", {"default": 0, "min": -12, "max": 12, "step": 1}),
                "tempo_scale": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("arranged_abc", "report")
    FUNCTION = "arrange"
    CATEGORY = CATEGORY

    def arrange(self, abc, harmony_mode, melody_skeleton, ins_arrangement, transpose_semitones, tempo_scale):
        if not abc or not abc.strip():
            return "", "No ABC score supplied (passed through empty)."
        arranged, report = arrange_abc(
            abc,
            harmony_mode=harmony_mode,
            melody_skeleton=melody_skeleton,
            ins_arrangement=ins_arrangement,
            transpose_semitones=transpose_semitones,
            tempo_scale=tempo_scale,
        )
        print("[ACE Creative ABC Arranger]", report)
        return arranged, report


class ACEFlashLoadABCFile:
    """Upload or select an .abc score file from ComfyUI/input (with optional paste fallback)."""

    @classmethod
    def _list_abc_files(cls) -> list[str]:
        try:
            import folder_paths

            root = Path(folder_paths.get_input_directory()).resolve()
            found = sorted(
                p.relative_to(root).as_posix()
                for p in root.rglob("*")
                if p.is_file() and p.suffix.lower() in (".abc", ".txt")
            )
            return ["(none)"] + found
        except Exception:
            return ["(none)"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "abc_file": (
                    cls._list_abc_files(),
                    {
                        "default": "(none)",
                        "tooltip": "Choose an uploaded .abc file from ComfyUI/input, or click 'Upload .abc file'.",
                    },
                ),
            },
            "optional": {
                "paste_abc": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "dynamicPrompts": False,
                        "tooltip": "Optional: paste ABC text directly (used only if abc_file is '(none)').",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING", "FLOAT", "STRING")
    RETURN_NAMES = ("abc", "score_seconds", "source_info")
    FUNCTION = "load_abc"
    CATEGORY = CATEGORY

    @classmethod
    def VALIDATE_INPUTS(cls, abc_file, paste_abc=""):
        if not abc_file or abc_file == "(none)":
            return True
        try:
            import folder_paths

            root = Path(folder_paths.get_input_directory()).resolve()
            path = (root / abc_file).resolve()
            if path.is_relative_to(root) and path.is_file():
                return True
            return f"ABC file not found in ComfyUI/input: {abc_file}"
        except Exception:
            return True

    @classmethod
    def IS_CHANGED(cls, abc_file, paste_abc=""):
        if not abc_file or abc_file == "(none)":
            return paste_abc
        try:
            import folder_paths

            root = Path(folder_paths.get_input_directory()).resolve()
            path = (root / abc_file).resolve()
            if path.is_relative_to(root) and path.is_file():
                st = path.stat()
                return f"{path}:{st.st_mtime_ns}:{st.st_size}"
        except Exception:
            pass
        return float("nan")

    def load_abc(self, abc_file, paste_abc=""):
        if abc_file and abc_file != "(none)":
            import folder_paths

            root = Path(folder_paths.get_input_directory()).resolve()
            path = (root / abc_file).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f"ABC file not found in ComfyUI/input: {abc_file}")
            text = path.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff")
            label = abc_file
        else:
            text = paste_abc or ""
            label = "pasted ABC" if text.strip() else ""

        if not text.strip():
            return "", 0.0, "No ABC supplied"

        meta = extract_abc_metadata(text)
        secs = float(meta.get("duration_seconds", 0.0))
        parts = [f"Loaded {label}"]
        if "bpm" in meta:
            parts.append(f"{meta['bpm']} BPM")
        if "keyscale" in meta:
            parts.append(str(meta["keyscale"]))
        if "meter" in meta:
            parts.append(str(meta["meter"]))
        if "bars" in meta:
            parts.append(f"{meta['bars']} bars")
        if secs > 0:
            parts.append(f"~{secs:.1f} s")
        info = " | ".join(parts)
        print("[ACE Token Lab]", info)
        return text, secs, info


class ACEFlashScoreTreatment:
    """Cleanly convert a transcribed ABC score (keep original, move vocal to instrumental, strip vocals, or chords only)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "abc": ("STRING", {"forceInput": True}),
                "score_treatment": (
                    list(SCORE_TREATMENT_MODES),
                    {
                        "default": SCORE_TREATMENT_MODES[0],
                        "tooltip": "Preserve original, move vocal melody to instrumental, remove vocal melody, or keep chords only.",
                    },
                ),
            }
        }

    RETURN_TYPES = ("STRING", "FLOAT", "STRING")
    RETURN_NAMES = ("abc", "score_seconds", "summary")
    FUNCTION = "treat"
    CATEGORY = CATEGORY

    def treat(self, abc, score_treatment):
        treated_abc, note = treat_abc_score(abc, treatment=score_treatment)
        meta = extract_abc_metadata(treated_abc)
        secs = float(meta.get("duration_seconds", 0.0))
        parts = [score_treatment]
        if "bpm" in meta:
            parts.append(f"{meta['bpm']} BPM")
        if "keyscale" in meta:
            parts.append(str(meta["keyscale"]))
        if "meter" in meta:
            parts.append(str(meta["meter"]))
        if "bars" in meta:
            parts.append(f"{meta['bars']} bars")
        if secs > 0:
            parts.append(f"~{secs:.1f} s")
        if note:
            parts.append(note)
        summary = " | ".join(parts)
        print("[ACE Score Treatment]", summary)
        return treated_abc, secs, summary


class ACEFlashSaveABCFile:
    """Save an ABC score to ComfyUI/output/scores/ without overwriting existing files."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "abc": ("STRING", {"forceInput": True}),
                "filename_prefix": (
                    "STRING",
                    {"default": "scores/transcribed_song", "dynamicPrompts": False},
                ),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("saved_path",)
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    def save(self, abc, filename_prefix):
        import folder_paths

        if not isinstance(abc, str) or not abc.strip() or "\x00" in abc:
            raise ValueError("Empty or invalid ABC score.")
        if not re.search(r"^K\s*:", abc, re.MULTILINE):
            raise ValueError("ABC score is missing its K: (key) header.")
        prefix = filename_prefix.strip().replace("\\", "/") or "scores/transcribed_song"
        if prefix.lower().endswith(".abc"):
            prefix = prefix[:-4]
        parts = prefix.split("/")
        if any(not p or p in (".", "..") or re.search(r'[<>:"|?*\x00-\x1f]', p) for p in parts):
            raise ValueError("Enter a safe relative filename prefix inside ComfyUI/output.")
        root = Path(folder_paths.get_output_directory()).resolve()
        folder = root.joinpath(*parts[:-1]).resolve()
        if not folder.is_relative_to(root):
            raise ValueError("Score destination must stay inside ComfyUI/output.")
        folder.mkdir(parents=True, exist_ok=True)
        counter = 1
        while True:
            path = folder / f"{parts[-1]}_{counter:05d}.abc"
            try:
                with path.open("xb") as handle:
                    handle.write(abc.encode("utf-8"))
                break
            except FileExistsError:
                counter += 1
        rel = path.relative_to(root).as_posix()
        print(f"[ACE Token Lab] Saved ABC score: {path}")
        return {"ui": {"text": [abc]}, "result": (rel,)}


def _format_abc_meta_badge(meta: dict[str, Any]) -> str:
    parts: list[str] = []
    if "bpm" in meta:
        parts.append(f"{meta['bpm']} BPM")
    if "keyscale" in meta:
        parts.append(str(meta["keyscale"]))
    if "meter" in meta:
        parts.append(str(meta["meter"]))
    if "bars" in meta:
        parts.append(f"{meta['bars']} bars")
    if "duration_seconds" in meta and float(meta["duration_seconds"]) > 0:
        secs = float(meta["duration_seconds"])
        mins, rem = divmod(int(round(secs)), 60)
        parts.append(f"~{mins}:{rem:02d} ({secs:.1f}s)" if mins else f"~{secs:.1f}s")
    return " · ".join(parts)


def _register_abc_http_routes() -> None:
    """Register dedicated ComfyUI endpoints for reliable .abc upload and live metadata inspection."""
    try:
        from aiohttp import web
        import folder_paths
        from server import PromptServer
    except Exception:
        return

    server = getattr(PromptServer, "instance", None)
    if server is None or getattr(server, "_ace_token_lab_abc_routes", False):
        return
    server._ace_token_lab_abc_routes = True

    @server.routes.post("/ace_flash_token_lab/upload_abc")
    async def upload_abc_route(request):
        try:
            post = await request.post()
            upload = post.get("file") or post.get("image")
            if upload is None or not hasattr(upload, "file"):
                return web.json_response({"error": "No file uploaded."}, status=400)
            raw_name = Path(getattr(upload, "filename", "score.abc")).name
            safe_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", raw_name).strip(" .") or "score.abc"
            if Path(safe_name).suffix.lower() not in (".abc", ".txt"):
                safe_name = safe_name + ".abc"
            data = upload.file.read(5 * 1024 * 1024 + 1)
            if len(data) > 5 * 1024 * 1024:
                return web.json_response({"error": "ABC file exceeds 5 MB limit."}, status=413)
            text = data.decode("utf-8", errors="replace").lstrip("\ufeff")
            if "\x00" in text or not text.strip():
                return web.json_response({"error": "Uploaded file is empty or not valid text."}, status=400)
            root = Path(folder_paths.get_input_directory()).resolve()
            dest = (root / safe_name).resolve()
            if not dest.is_relative_to(root):
                return web.json_response({"error": "Invalid filename."}, status=400)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text, encoding="utf-8")
            meta = extract_abc_metadata(text)
            return web.json_response(
                {
                    "name": dest.relative_to(root).as_posix(),
                    "meta": meta,
                    "badge": _format_abc_meta_badge(meta),
                }
            )
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=500)

    @server.routes.get("/ace_flash_token_lab/abc_info")
    async def abc_info_route(request):
        rel = (request.query.get("name") or "").strip()
        if not rel or rel == "(none)":
            return web.json_response({"meta": {}, "badge": ""})
        try:
            root = Path(folder_paths.get_input_directory()).resolve()
            path = (root / rel).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                return web.json_response({"meta": {}, "badge": "File not found"}, status=404)
            text = path.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff")
            meta = extract_abc_metadata(text)
            return web.json_response({"meta": meta, "badge": _format_abc_meta_badge(meta)})
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=500)


_register_abc_http_routes()


class ACEFlashHissyfilter:
    """Optional post-filter for 48 kHz ACE Music V1 Flash decoded audio (mcnameface/Hissyfilter)."""

    @classmethod
    def _find_weights(cls) -> Path | None:
        candidates: list[Path] = []
        try:
            import folder_paths

            models_dir = Path(folder_paths.models_dir)
            candidates.extend(
                [
                    models_dir / "audio_encoders" / "hissyfilter.safetensors",
                    models_dir / "hissyfilter" / "hissyfilter.safetensors",
                    models_dir / "hissyfilter.safetensors",
                ]
            )
        except Exception:
            pass
        pkg_dir = Path(__file__).resolve().parent
        candidates.extend(
            [
                pkg_dir / "weights" / "hissyfilter.safetensors",
                pkg_dir / "hissyfilter.safetensors",
                pkg_dir.parent / "external_tests" / "hissyfilter" / "hissyfilter.safetensors",
            ]
        )
        for p in candidates:
            if p.is_file():
                return p
        return None

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "strength": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 2.5,
                        "step": 0.05,
                        "tooltip": "0.0 = off (bypass), 1.0 = standard ACE Flash de-hissing (recommended), 1.5 = stronger cleanup.",
                    },
                ),
                "chunk_seconds": (
                    "FLOAT",
                    {
                        "default": 30.0,
                        "min": 3.0,
                        "max": 60.0,
                        "step": 1.0,
                        "tooltip": "Processing chunk length in seconds (lower uses less VRAM; audio output is identical).",
                    },
                ),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "filter_audio"
    CATEGORY = CATEGORY

    def filter_audio(self, audio, strength: float = 1.0, chunk_seconds: float = 30.0):
        import torch
        import torch.nn.functional as F
        from .hissyfilter_model import SR, load_hissyfilter

        if float(strength) <= 0.0:
            return (audio,)

        weights = self._find_weights()
        if weights is None:
            print(
                "[ACE Token Lab] Hissyfilter weights not found — passing audio through untouched. "
                "To enable de-hissing, download hissyfilter.safetensors from "
                "https://huggingface.co/mcnameface/ACE-Music-v1-Flash-hissyfilter "
                "and place it in ComfyUI/models/audio_encoders/."
            )
            return (audio,)

        sr = int(audio["sample_rate"])
        w = audio["waveform"].detach().float().cpu()
        if w.ndim == 3:
            w = w[0]
        elif w.ndim == 1:
            w = w.unsqueeze(0)
        if w.shape[0] == 1:
            w = w.repeat(2, 1)
        elif w.shape[0] > 2:
            w = w[:2]
        if sr != SR:
            try:
                from math import gcd
                import numpy as np
                from scipy.signal import resample_poly

                g = gcd(sr, SR)
                arr = resample_poly(w.numpy(), SR // g, sr // g, axis=-1).astype(np.float32)
                w = torch.from_numpy(arr)
            except Exception:
                new_len = max(1, int(round(w.shape[-1] * (SR / float(sr)))))
                w = F.interpolate(w.unsqueeze(0), size=new_len, mode="linear", align_corners=False)[0]
        w = w.contiguous()

        try:
            import comfy.model_management as mm

            device = mm.get_torch_device()
        except Exception:
            mm = None
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        net = load_hissyfilter(str(weights), str(device))
        try:
            with torch.inference_mode():
                out = net.apply(w.to(device), strength=float(strength), chunk_s=float(chunk_seconds))
                out = out.detach().float().cpu().unsqueeze(0)
        finally:
            del net
            if mm is not None:
                mm.soft_empty_cache()
            elif torch.cuda.is_available():
                torch.cuda.empty_cache()

        print(f"[ACE Token Lab] Applied Hissyfilter (strength={float(strength):.2f}, weights={weights.name})")
        return ({"waveform": out, "sample_rate": SR},)


NODE_CLASS_MAPPINGS = {
    "ACEFlashGuidedGenerator": ACEFlashGuidedGenerator,
    "ACEFlashAdvancedOptions": ACEFlashAdvancedOptions,
    "ACEFlashScoreTreatment": ACEFlashScoreTreatment,
    "ACEFlashLoadABCFile": ACEFlashLoadABCFile,
    "ACEFlashSaveABCFile": ACEFlashSaveABCFile,
    "ACEFlashCreativeABCArranger": ACEFlashCreativeABCArranger,
    "ACEFlashSaveTokenBundle": ACEFlashSaveTokenBundle,
    "ACEFlashLoadTokenBundle": ACEFlashLoadTokenBundle,
    "ACEFlashReconditionTokens": ACEFlashReconditionTokens,
    "ACEFlashHissyfilter": ACEFlashHissyfilter,
    # Backward compatibility for earlier v1 test workflow:
    "ACEFlashGuidedTokenGenerator": ACEFlashGuidedTokenGenerator,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ACEFlashGuidedGenerator": "ACE Flash · Guided Music Generator",
    "ACEFlashAdvancedOptions": "ACE Flash · Advanced Options",
    "ACEFlashScoreTreatment": "ACE Flash · ABC Score Treatment",
    "ACEFlashLoadABCFile": "ACE Flash · Load ABC File",
    "ACEFlashSaveABCFile": "ACE Flash · Save ABC File",
    "ACEFlashCreativeABCArranger": "ACE Flash · Creative ABC Arranger",
    "ACEFlashSaveTokenBundle": "ACE Flash · Save Token Bundle",
    "ACEFlashLoadTokenBundle": "ACE Flash · Load Token Bundle",
    "ACEFlashReconditionTokens": "ACE Flash · Recondition Frozen Tokens (DiT)",
    "ACEFlashHissyfilter": "ACE Flash · Hissyfilter (Post-Filter)",
    "ACEFlashGuidedTokenGenerator": "ACE Flash · Guided Generator (Legacy Full)",
}
