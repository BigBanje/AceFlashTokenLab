"""ComfyUI custom nodes for ACE Flash Token Lab.

Lean, self-contained node pack for ACE Music V1 Flash without modifying ComfyUI core.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from .abc_tools import (
    SCORE_TREATMENT_MODES,
    extract_abc_metadata,
    process_abc_score,
)
from .flash_engine import (
    encode_dit_conditioning,
    run_guided_generation_pipeline,
    run_section_repaint_pipeline,
)
from .sampler_core import (
    FRAMES_PER_SECOND,
    GuidanceScheduleConfig,
    MusicalSamplerConfig,
)
from .token_bundle import (
    companion_latent_path,
    embed_take_in_flac_bytes,
    extract_take_from_flac_bytes,
    flac_has_embedded_take,
    format_diagnostics,
    load_any_take,
    save_bundle_json,
    save_companion_latent,
    slice_prefix_codes,
    summarize_bundle_dict,
    summarize_bundle_info,
    validate_token_bundle,
)

CATEGORY = "audio/ACE Flash Token Lab"
DEFAULT_NEG_CAPTION = ""

# Stock ACE Music V1 Flash music-stage sampling defaults (exact ComfyUI parity).
_STOCK_SAMPLER_DEFAULTS: dict[str, Any] = {
    "repetition_mode": "native_exp",
    "repetition_penalty": 1.2,
    "penalty_window": 50,
    "presence_penalty": 0.25,
    "frequency_penalty": 0.12,
    "sustain_protect_prob": 0.65,
    "temperature": 1.0,
    "adaptive_temp": False,
    "temp_min": 0.80,
    "temp_max": 1.15,
    "min_p": 0.0,
    "top_k": 100,
    "top_p": 0.95,
}

SCORE_MODE_MAP = {
    "Full score": "full_vs_no_abc",
    "Melody only (lock chords)": "full_vs_chords_only",
}

KEY_OPTIONS = (
    "Auto",
    "C major", "C minor", "C# major", "C# minor", "Db major", "Db minor",
    "D major", "D minor", "Eb major", "Eb minor", "E major", "E minor",
    "F major", "F minor", "F# major", "F# minor", "Gb major", "Gb minor",
    "G major", "G minor", "Ab major", "Ab minor", "A major", "A minor",
    "Bb major", "Bb minor", "B major", "B minor",
)

TIME_SIG_OPTIONS = ("Auto", "4/4", "3/4", "6/8", "2/4", "5/4", "7/8", "12/8")

LANGUAGE_OPTIONS = (
    "Auto", "en", "es", "fr", "de", "it", "pt", "ja", "ko", "zh", "ru", "hi", "ar",
    "zxx (Instrumental)",
)

_SAMPLER_OVERRIDE_KEYS = (
    "repetition_mode", "repetition_penalty", "penalty_window", "presence_penalty",
    "frequency_penalty", "sustain_protect_prob", "temperature", "adaptive_temp",
    "temp_min", "temp_max", "min_p", "top_k", "top_p",
)


def _build_sampler_config(
    adv: dict[str, Any],
    *,
    style_strength: float,
    score_adherence: float = 1.0,
) -> tuple[MusicalSamplerConfig, str]:
    sampler_vals = dict(_STOCK_SAMPLER_DEFAULTS)
    if adv.get("override_sampler"):
        for k in _SAMPLER_OVERRIDE_KEYS:
            if k in adv:
                sampler_vals[k] = adv[k]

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
    cfg = MusicalSamplerConfig(
        temperature=float(sampler_vals["temperature"]),
        adaptive_temp=bool(sampler_vals["adaptive_temp"]),
        temp_min=float(sampler_vals["temp_min"]),
        temp_max=float(sampler_vals["temp_max"]),
        top_k=int(sampler_vals["top_k"]),
        top_p=float(sampler_vals["top_p"]),
        min_p=float(sampler_vals["min_p"]),
        repetition_mode=str(sampler_vals["repetition_mode"]),
        penalty_window=int(sampler_vals["penalty_window"]),
        repetition_penalty=float(sampler_vals["repetition_penalty"]),
        presence_penalty=float(sampler_vals["presence_penalty"]),
        frequency_penalty=float(sampler_vals["frequency_penalty"]),
        sustain_protect_prob=float(sampler_vals["sustain_protect_prob"]),
        score_guidance_scale=float(score_adherence),
        score_apc_beta=min(apc_beta, 0.02),
        style_guidance_scale=float(style_strength),
        style_apc_beta=apc_beta,
        style_schedule=style_sched,
        timeline_mix_schedule=timeline_sched,
    )
    return cfg, timeline_b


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


class ACEFlashGuidedGenerator:
    """Guided music-token generator for ACE Music V1 Flash."""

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
                        "tooltip": "Describe the genre, instruments, vocal character, and production you want.",
                    },
                ),
                "negative_caption": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": DEFAULT_NEG_CAPTION,
                        "dynamicPrompts": False,
                        "tooltip": "Optional traits to avoid (active when style_strength > 0). Leave blank for pure caption boost.",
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
                        "tooltip": "Song length in seconds. 0 = Auto (matches uploaded .abc length, or defaults to 30 s).",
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
                        "tooltip": "Vocal language. Auto detects from lyrics (or instrumental when blank).",
                    },
                ),
                "seed": (
                    "INT",
                    {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True},
                ),
                "style_strength": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 2.5,
                        "step": 0.05,
                        "tooltip": "0.0 = off (1x speed). Raise to 1.0–1.6 for stronger style/vocal steering (~2x LM time).",
                    },
                ),
                "score_adherence": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "1.0 = moderate influence (stock ACE — can drift on complex scores). Lower (0.4–0.7) = loose inspiration; raise (1.3–1.5) = faithful score lock.",
                    },
                ),
                "score_adherence_mode": (
                    list(SCORE_MODE_MAP.keys()),
                    {
                        "default": "Full score",
                        "tooltip": "Applies when score_adherence != 1.0: Full score adjusts chords + melody; Melody only locks chords.",
                    },
                ),
            },
            "optional": {
                "abc": (
                    "STRING",
                    {
                        "forceInput": True,
                        "tooltip": "Optional .abc score wired from Load ABC File or ABC Score Tools.",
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
        abc="",
        advanced_options=None,
    ):
        adv = dict(advanced_options or {})
        sampler_cfg, timeline_b = _build_sampler_config(
            adv,
            style_strength=float(style_strength),
            score_adherence=float(score_adherence),
        )

        score_contrast_mode = SCORE_MODE_MAP.get(score_adherence_mode, "full_vs_no_abc")
        if abs(float(score_adherence) - 1.0) <= 1e-6:
            score_contrast_mode = "none"

        prefix_codes = None
        parent_sha = None
        prefix_bundle = adv.get("prefix_bundle")
        prefix_keep_seconds = float(adv.get("prefix_keep_seconds", 0.0))
        if prefix_bundle is not None and prefix_keep_seconds > 0.0:
            prefix_codes, _ = slice_prefix_codes(prefix_bundle, prefix_keep_seconds)
            parent_sha = prefix_bundle.get("codes_sha256")

        generation_settings = {
            "caption": str(caption or ""),
            "negative_caption": str(negative_caption or ""),
            "lyrics": str(lyrics or ""),
            "duration": float(duration),
            "bpm": int(bpm),
            "key": str(key),
            "time_signature": str(time_signature),
            "language": str(language),
            "seed": int(seed),
            "style_strength": float(style_strength),
            "score_adherence": float(score_adherence),
            "score_adherence_mode": str(score_adherence_mode),
        }

        pos_cond, neg_cond, seconds, bundle = run_guided_generation_pipeline(
            clip,
            caption=caption,
            lyrics=lyrics,
            duration=duration,
            seed=seed,
            plan=str(adv.get("plan_override", "") or ""),
            use_abc=bool(adv.get("use_abc", True)),
            abc=abc or "",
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
            extra={"generation_settings": generation_settings},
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
                "use_abc": ("BOOLEAN", {"default": True, "tooltip": "Allow ACE to compose an ABC score when none is supplied."}),
                "style_schedule": (["constant", "front_loaded", "cosine_decay"], {"default": "constant"}),
                "style_onset_seconds": ("FLOAT", {"default": 6.0, "min": 0.0, "max": 120.0, "step": 0.5}),
                "style_decay_end_seconds": ("FLOAT", {"default": 14.0, "min": 0.0, "max": 240.0, "step": 0.5}),
                "style_floor_ratio": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.05}),
                "apc_beta": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 0.5, "step": 0.01}),
                "dit_caption_override": ("STRING", {"multiline": True, "default": "", "dynamicPrompts": False}),
                "timeline_caption_b": ("STRING", {"multiline": True, "default": "", "dynamicPrompts": False}),
                "timeline_ramp_start": ("FLOAT", {"default": 12.0, "min": 0.0, "max": 600.0, "step": 0.5}),
                "timeline_ramp_end": ("FLOAT", {"default": 20.0, "min": 0.0, "max": 600.0, "step": 0.5}),
                "loop_depth": ("INT", {"default": 2, "min": 1, "max": 8}),
                "kv_cache_mode": (["auto", "bf16_exact"], {"default": "auto"}),
                "override_sampler": ("BOOLEAN", {"default": False}),
                "repetition_mode": (["native_exp", "additive_capped", "motif_safe_antistall", "none"], {"default": "native_exp"}),
                "repetition_penalty": ("FLOAT", {"default": 1.2, "min": 1.0, "max": 2.0, "step": 0.01}),
                "penalty_window": ("INT", {"default": 50, "min": 0, "max": 200}),
                "presence_penalty": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 3.0, "step": 0.05}),
                "frequency_penalty": ("FLOAT", {"default": 0.12, "min": 0.0, "max": 1.5, "step": 0.02}),
                "sustain_protect_prob": ("FLOAT", {"default": 0.65, "min": 0.0, "max": 1.0, "step": 0.05}),
                "temperature": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "adaptive_temp": ("BOOLEAN", {"default": False}),
                "temp_min": ("FLOAT", {"default": 0.80, "min": 0.1, "max": 1.5, "step": 0.05}),
                "temp_max": ("FLOAT", {"default": 1.15, "min": 0.5, "max": 2.0, "step": 0.05}),
                "min_p": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.5, "step": 0.01}),
                "top_k": ("INT", {"default": 100, "min": 0, "max": 2000}),
                "top_p": ("FLOAT", {"default": 0.95, "min": 0.05, "max": 1.0, "step": 0.01}),
            },
            "optional": {
                "plan_override": ("STRING", {"multiline": True, "default": "", "dynamicPrompts": False}),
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


class ACEFlashSaveTokenBundle:
    """Save a Music Token Studio `.acetok.json` bundle (and optional `.acelat.safetensors` latent) inside ComfyUI/output."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "token_bundle": ("ACE_TOKEN_BUNDLE",),
                "filename_prefix": ("STRING", {"default": "ace_tokens/take", "dynamicPrompts": False}),
                "include_per_frame_telemetry": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "latent": (
                    "LATENT",
                    {
                        "tooltip": "Optional: connect KSampler's LATENT output to save a tiny .acelat.safetensors audio fingerprint so this take can be extended or repainted later.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("saved_path",)
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    def save(self, token_bundle, filename_prefix, include_per_frame_telemetry, latent=None):
        import folder_paths

        bundle = validate_token_bundle(token_bundle)
        prefix = filename_prefix.strip().replace("\\", "/") or "ace_tokens/take"
        if prefix.endswith(".acetok.json"):
            prefix = prefix[:-12]
        parts = prefix.split("/")
        if any(not p or p in (".", "..") or re.search(r'[<>:"|?*\x00-\x1f]', p) for p in parts):
            raise ValueError("Enter a safe relative filename prefix inside ComfyUI/output.")
        root = Path(folder_paths.get_output_directory()).resolve()
        folder = root.joinpath(*parts[:-1]).resolve()
        if not folder.is_relative_to(root):
            raise ValueError("Bundle destination must stay inside ComfyUI/output.")
        folder.mkdir(parents=True, exist_ok=True)
        counter = 1
        while True:
            path = folder / f"{parts[-1]}_{counter:05d}.acetok.json"
            if not path.exists():
                break
            counter += 1
        save_bundle_json(bundle, path, include_series=bool(include_per_frame_telemetry))
        saved_latent = False
        if isinstance(latent, dict) and latent.get("samples") is not None:
            save_companion_latent(latent["samples"], path)
            saved_latent = True
        rel = path.relative_to(root).as_posix()
        suffix = " (+ audio fingerprint)" if saved_latent else ""
        print(f"[ACE Token Lab] Saved token bundle{suffix}: {path}")
        return {"ui": {"text": [rel]}, "result": (rel,)}


class ACEFlashSaveSong:
    """Save playable FLAC audio with the ACE Flash token bundle & audio fingerprint embedded in metadata."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "token_bundle": ("ACE_TOKEN_BUNDLE",),
                "filename_prefix": (
                    "STRING",
                    {
                        "default": "audio/ace_song",
                        "dynamicPrompts": False,
                        "tooltip": "Output filename prefix inside ComfyUI/output. Saves a single playable .flac with tokens, settings, and repaint fingerprint embedded inside.",
                    },
                ),
            },
            "optional": {
                "latent": (
                    "LATENT",
                    {
                        "tooltip": "Connect KSampler's LATENT output to embed the lossless audio fingerprint inside the .flac (enables Extend & Repaint later).",
                    },
                ),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "saved_path")
    FUNCTION = "save_song"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY

    def save_song(self, audio, token_bundle, filename_prefix="audio/ace_song", latent=None, prompt=None, extra_pnginfo=None):
        import io
        import json
        import av
        import folder_paths

        if audio is None or not isinstance(audio, dict) or audio.get("waveform") is None:
            raise ValueError("ACEFlashSaveSong: input audio is missing.")

        bundle = validate_token_bundle(token_bundle)
        latent_samples = latent.get("samples") if isinstance(latent, dict) else None

        output_root = Path(folder_paths.get_output_directory()).resolve()
        full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix.strip() or "audio/ace_song", str(output_root)
        )
        out_dir = Path(full_output_folder).resolve()
        if not out_dir.is_relative_to(output_root):
            raise ValueError("Song destination must stay inside ComfyUI/output.")
        out_dir.mkdir(parents=True, exist_ok=True)

        disable_meta = False
        try:
            from comfy.cli_args import args as comfy_args

            disable_meta = bool(getattr(comfy_args, "disable_metadata", False))
        except Exception:
            pass

        metadata: dict[str, str] = {}
        if not disable_meta:
            if prompt is not None:
                metadata["prompt"] = json.dumps(prompt)
            if isinstance(extra_pnginfo, dict):
                for key, val in extra_pnginfo.items():
                    metadata[str(key)] = json.dumps(val)

        waveforms = audio["waveform"].detach().float().cpu()
        if waveforms.ndim == 2:
            waveforms = waveforms.unsqueeze(0)
        sample_rate = int(audio["sample_rate"])

        ui_results: list[dict[str, str]] = []
        saved_rel = ""
        for batch_idx, wf in enumerate(waveforms):
            fname_base = filename.replace("%batch_num%", str(batch_idx))
            while True:
                file_name = f"{fname_base}_{counter:05}_.flac"
                out_path = out_dir / file_name
                if not out_path.exists():
                    break
                counter += 1

            buf = io.BytesIO()
            container = av.open(buf, mode="w", format="flac")
            for k, v in metadata.items():
                container.metadata[k] = v
            layout = "mono" if wf.shape[0] == 1 else "stereo"
            stream = container.add_stream("flac", rate=sample_rate, layout=layout)
            frame = av.AudioFrame.from_ndarray(
                wf.movedim(0, 1).reshape(1, -1).contiguous().numpy(),
                format="flt",
                layout=layout,
            )
            frame.sample_rate = sample_rate
            frame.pts = 0
            for pkt in stream.encode(frame):
                container.mux(pkt)
            for pkt in stream.encode(None):
                container.mux(pkt)
            container.close()

            lat_slice = None
            if latent_samples is not None:
                lat_slice = latent_samples[batch_idx : batch_idx + 1] if latent_samples.shape[0] > batch_idx else latent_samples[:1]
            final_bytes = embed_take_in_flac_bytes(buf.getvalue(), bundle, lat_slice)
            out_path.write_bytes(final_bytes)

            saved_rel = out_path.relative_to(output_root).as_posix()
            ui_results.append({"filename": file_name, "subfolder": subfolder, "type": "output"})
            tag = "tokens + audio fingerprint" if lat_slice is not None else "tokens only"
            print(f"[ACE Token Lab] Saved self-contained FLAC ({tag}): {out_path}")
            counter += 1

        return {"ui": {"audio": ui_results}, "result": (audio, saved_rel)}


_UPLOADED_TAKE_PREFIX = "[uploaded] "


def _resolve_take_path(spec: str) -> Path:
    """Safely resolve a take selector (`output` relative path or `[uploaded] <file>` in `input/ace_songs/`)."""
    import folder_paths

    raw = (spec or "").strip()
    if not raw or raw == "(none)":
        raise ValueError("No song or take selected.")

    if raw.startswith(_UPLOADED_TAKE_PREFIX):
        rel = raw[len(_UPLOADED_TAKE_PREFIX) :].strip()
        base = (Path(folder_paths.get_input_directory()).resolve() / "ace_songs").resolve()
        path = (base / rel).resolve()
        if not path.is_relative_to(base):
            raise ValueError("Uploaded song path must stay inside ComfyUI/input/ace_songs.")
        return path

    root = Path(folder_paths.get_output_directory()).resolve()
    p_raw = Path(raw)
    path = p_raw.resolve() if p_raw.is_absolute() else (root / p_raw).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Take path must stay inside ComfyUI/output.")
    return path


def _list_saved_token_bundles() -> list[str]:
    """List saved self-contained `.flac` songs (with ACET metadata) and legacy `.acetok.json` takes, newest first."""
    try:
        import folder_paths

        entries: list[tuple[float, str]] = []
        out_root = Path(folder_paths.get_output_directory()).resolve()
        if out_root.is_dir():
            for p in out_root.rglob("*.flac"):
                if p.is_file() and flac_has_embedded_take(p):
                    entries.append((p.stat().st_mtime, p.relative_to(out_root).as_posix()))
            for p in out_root.rglob("*.acetok.json"):
                if p.is_file():
                    entries.append((p.stat().st_mtime, p.relative_to(out_root).as_posix()))

        up_root = (Path(folder_paths.get_input_directory()).resolve() / "ace_songs").resolve()
        if up_root.is_dir():
            for p in up_root.rglob("*"):
                if not p.is_file():
                    continue
                low = p.name.lower()
                if (low.endswith(".flac") and flac_has_embedded_take(p)) or low.endswith(".acetok.json"):
                    rel = p.relative_to(up_root).as_posix()
                    entries.append((p.stat().st_mtime, _UPLOADED_TAKE_PREFIX + rel))

        entries.sort(key=lambda item: item[0], reverse=True)
        labels = [label for _, label in entries]
        return labels if labels else ["(none)"]
    except Exception:
        return ["(none)"]


class ACEFlashLoadTokenBundle:
    """Load an ACE Flash take from any saved `.flac` song (embedded metadata) or legacy `.acetok.json`."""

    @classmethod
    def INPUT_TYPES(cls):
        choices = _list_saved_token_bundles()
        return {
            "required": {
                "token_file": (
                    choices,
                    {
                        "default": choices[0],
                        "tooltip": "Pick any saved .flac song (with embedded take) or legacy .acetok.json (newest first), or click 'Upload song (.flac)' below.",
                    },
                ),
            }
        }

    RETURN_TYPES = ("ACE_TOKEN_BUNDLE", "FLOAT", "STRING", "STRING", "LATENT")
    RETURN_NAMES = ("token_bundle", "seconds", "abc", "diagnostics", "latent")
    FUNCTION = "load"
    CATEGORY = CATEGORY

    @classmethod
    def VALIDATE_INPUTS(cls, token_file):
        if not token_file or token_file == "(none)":
            return True
        try:
            path = _resolve_take_path(token_file)
            if path.is_file():
                return True
            return f"Song/take not found: {token_file}"
        except Exception as exc:
            return str(exc)

    @classmethod
    def IS_CHANGED(cls, token_file):
        if not token_file or token_file == "(none)":
            return ""
        try:
            path = _resolve_take_path(token_file)
            if path.is_file():
                st = path.stat()
                lat_sig = ""
                if path.suffix.lower() != ".flac":
                    lat_p = companion_latent_path(path)
                    if lat_p.is_file():
                        lat_sig = f":{lat_p.stat().st_mtime_ns}:{lat_p.stat().st_size}"
                return f"{path}:{st.st_mtime_ns}:{st.st_size}{lat_sig}"
        except Exception:
            pass
        return float("nan")

    def load(self, token_file):
        if not token_file or token_file == "(none)":
            raise ValueError(
                "No song/take selected. Generate a song in '1 - Music Generator.json' first, then click 'Refresh songs' or 'Upload song (.flac)'."
            )
        path = _resolve_take_path(token_file)
        bundle, lat_tensor = load_any_take(path)
        seconds = len(bundle["audio_codes"]) / float(FRAMES_PER_SECOND)
        latent_out = {"samples": lat_tensor, "type": "audio"} if lat_tensor is not None else None
        return bundle, seconds, bundle.get("abc", ""), format_diagnostics(bundle), latent_out


class ACEFlashReconditionTokens:
    """Re-render exact saved music tokens with a new mix/recording caption or KSampler cfg/seed."""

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
                        "tooltip": "New mix/recording/timbre description for re-rendering these exact music tokens.",
                    },
                ),
                "negative_dit_caption": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": DEFAULT_NEG_CAPTION,
                        "dynamicPrompts": False,
                        "tooltip": "Optional negative mix caption aligned to the same music tokens (used when KSampler cfg > 1.0).",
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
            clip, codes=codes, dit_caption=dit_cap, lyrics=lyrics, meta=meta, duration=dur,
            bpm_override=bpm_override, key_override=key_override, meter_override=meter_override,
        )
        neg = encode_dit_conditioning(
            clip, codes=codes, dit_caption=negative_dit_caption.strip(), lyrics=lyrics, meta=meta, duration=dur,
            bpm_override=bpm_override, key_override=key_override, meter_override=meter_override,
        )
        seconds = len(codes) / float(FRAMES_PER_SECOND)
        diag = (
            f"Reconditioned frozen codes ({len(codes)} frames, {seconds:.2f} s, sha={bundle['codes_sha256'][:16]}...)\n"
            f"DiT positive caption: {dit_cap[:120]}\n"
            f"DiT negative caption: {negative_dit_caption.strip()[:120] or '(empty)'}"
        )
        return pos, neg, seconds, diag


class ACEFlashSectionRepaint:
    """Bit-locked Song Extension & Middle Section Rewrite for ACE Music V1 Flash."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "token_bundle": ("ACE_TOKEN_BUNDLE",),
                "source_latent": ("LATENT",),
                "mode": (
                    ["Extend song", "Rewrite middle"],
                    {
                        "default": "Extend song",
                        "tooltip": "'Extend song' locks 0..start_seconds and extends out to end_seconds. 'Rewrite middle' locks both before start_seconds and after end_seconds.",
                    },
                ),
                "start_seconds": (
                    "FLOAT",
                    {
                        "default": 24.0,
                        "min": 0.0,
                        "max": 600.0,
                        "step": 0.2,
                        "tooltip": "Where the edit starts (seconds). Everything before this stays 100% locked. Tip: place cuts cleanly between vocal phrases.",
                    },
                ),
                "end_seconds": (
                    "FLOAT",
                    {
                        "default": 40.0,
                        "min": 0.4,
                        "max": 600.0,
                        "step": 0.2,
                        "tooltip": "Where the edit ends (seconds). In 'Extend song', this is the new total song length. In 'Rewrite middle', everything after this stays 100% locked.",
                    },
                ),
                "lyrics": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "dynamicPrompts": False,
                        "tooltip": "Full lyrics for the song (locked lines + your new/edited lines). Leave blank to reuse the take's lyrics, or click 'Load lyrics & caption from take'.",
                    },
                ),
                "caption": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "dynamicPrompts": False,
                        "tooltip": "Optional style description. Leave blank to reuse the take's exact caption (recommended for seamless voice & mix match).",
                    },
                ),
                "negative_caption": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": DEFAULT_NEG_CAPTION,
                        "dynamicPrompts": False,
                        "tooltip": "Optional traits to avoid (active when style_strength > 0).",
                    },
                ),
                "seed": (
                    "INT",
                    {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True},
                ),
                "style_strength": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 2.5,
                        "step": 0.05,
                        "tooltip": "0.0 = off (1x speed). Raise to 1.0–1.6 for stronger steering (~2x LM time).",
                    },
                ),
            },
            "optional": {
                "advanced_options": (
                    "ACE_ADVANCED_OPTIONS",
                    {"tooltip": "Optional: connect ACE Flash · Advanced Options for expert overrides."},
                ),
            },
        }

    RETURN_TYPES = ("MODEL", "CONDITIONING", "CONDITIONING", "LATENT", "ACE_TOKEN_BUNDLE", "STRING")
    RETURN_NAMES = ("model", "positive", "negative_aligned", "latent", "token_bundle", "diagnostics")
    FUNCTION = "repaint"
    CATEGORY = CATEGORY

    def repaint(
        self,
        model,
        clip,
        token_bundle,
        source_latent,
        mode,
        start_seconds,
        end_seconds,
        lyrics,
        caption,
        negative_caption,
        seed,
        style_strength,
        advanced_options=None,
    ):
        adv = dict(advanced_options or {})
        sampler_cfg, _ = _build_sampler_config(
            adv,
            style_strength=float(style_strength),
            score_adherence=1.0,
        )
        patched_model, pos_cond, neg_cond, latent_out, new_bundle, diag = run_section_repaint_pipeline(
            model,
            clip,
            token_bundle=token_bundle,
            source_latent=source_latent,
            mode=str(mode),
            start_seconds=float(start_seconds),
            end_seconds=float(end_seconds),
            lyrics=str(lyrics or ""),
            caption=str(caption or ""),
            negative_caption=str(negative_caption or ""),
            seed=int(seed),
            sampler_cfg=sampler_cfg,
            loop_depth=int(adv.get("loop_depth", 2)),
            kv_cache_mode=str(adv.get("kv_cache_mode", "auto")),
            dit_caption_override=str(adv.get("dit_caption_override", "") or ""),
        )
        print("[ACE Token Lab]\n" + diag)
        return patched_model, pos_cond, neg_cond, latent_out, new_bundle, diag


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
        _ = paste_abc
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
        badge = _format_abc_meta_badge(meta)
        info = f"Loaded {label}" + (f" | {badge}" if badge else "")
        print("[ACE Token Lab]", info)
        return text, secs, info


class ACEFlashABCTools:
    """Clean ABC score tools: score treatment (vocal->ins, strip vocals, chords only), transpose, and tempo scale."""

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
                "transpose_semitones": (
                    "INT",
                    {
                        "default": 0,
                        "min": -12,
                        "max": 12,
                        "step": 1,
                        "tooltip": "Shift key & notes up or down by half-steps (-12 to +12). 0 = unchanged.",
                    },
                ),
                "tempo_scale": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.5,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "Speed up (>1.0) or slow down (<1.0) the score BPM. 1.0 = unchanged.",
                    },
                ),
            }
        }

    RETURN_TYPES = ("STRING", "FLOAT", "STRING")
    RETURN_NAMES = ("abc", "score_seconds", "summary")
    FUNCTION = "process"
    CATEGORY = CATEGORY

    def process(self, abc, score_treatment, transpose_semitones=0, tempo_scale=1.0):
        treated, note = process_abc_score(
            abc,
            score_treatment=score_treatment,
            transpose_semitones=int(transpose_semitones),
            tempo_scale=float(tempo_scale),
        )
        if not treated.strip():
            return "", 0.0, "No ABC supplied"
        meta = extract_abc_metadata(treated)
        secs = float(meta.get("duration_seconds", 0.0))
        badge = _format_abc_meta_badge(meta)
        summary = " | ".join(p for p in (badge, note) if p)
        print("[ACE ABC Tools]", summary)
        return treated, secs, summary


class ACEFlashSaveABCFile:
    """Save an ABC score to ComfyUI/output/scores/ without overwriting existing files."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "abc": ("STRING", {"forceInput": True}),
                "filename_prefix": ("STRING", {"default": "scores/transcribed_song", "dynamicPrompts": False}),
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


def _prep_stereo_48k(waveform, sample_rate: int, target_sr: int):
    import torch
    import torch.nn.functional as F

    w = waveform.detach().float().cpu()
    if w.ndim == 3:
        w = w[0]
    elif w.ndim == 1:
        w = w.unsqueeze(0)
    if w.shape[0] == 1:
        w = w.repeat(2, 1)
    elif w.shape[0] > 2:
        w = w[:2]
    if sample_rate != target_sr:
        try:
            from math import gcd
            import numpy as np
            from scipy.signal import resample_poly

            g = gcd(sample_rate, target_sr)
            arr = resample_poly(w.numpy(), target_sr // g, sample_rate // g, axis=-1).astype(np.float32)
            w = torch.from_numpy(arr)
        except Exception:
            new_len = max(1, int(round(w.shape[-1] * (target_sr / float(sample_rate)))))
            w = F.interpolate(w.unsqueeze(0), size=new_len, mode="linear", align_corners=False)[0]
    return w.contiguous()


class ACEFlashHissyfilter:
    """Optional 48 kHz post-filter for ACE Music V1 Flash decoded audio (mcnameface/Hissyfilter)."""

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
        return next((p for p in candidates if p.is_file()), None)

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
                        "tooltip": "Chunk length in seconds (lower uses less VRAM; output sound is identical).",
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
        from .hissyfilter_model import SR, load_hissyfilter

        if float(strength) <= 0.0:
            return (audio,)

        weights = self._find_weights()
        if weights is None:
            print(
                "[ACE Token Lab] Hissyfilter weights not found — passing audio through untouched. "
                "Download hissyfilter.safetensors from https://huggingface.co/mcnameface/ACE-Music-v1-Flash-hissyfilter "
                "and place it in ComfyUI/models/audio_encoders/."
            )
            return (audio,)

        w = _prep_stereo_48k(audio["waveform"], int(audio["sample_rate"]), SR)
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


def _save_uploaded_abc(raw_name: str, data: bytes, input_dir: Path) -> dict[str, Any]:
    safe_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", Path(raw_name).name).strip(" .") or "score.abc"
    if Path(safe_name).suffix.lower() not in (".abc", ".txt"):
        safe_name = safe_name + ".abc"
    text = data.decode("utf-8", errors="replace").lstrip("\ufeff")
    if "\x00" in text or not text.strip():
        raise ValueError("Uploaded file is empty or not valid text.")
    root = input_dir.resolve()
    dest = (root / safe_name).resolve()
    if not dest.is_relative_to(root):
        raise ValueError("Invalid filename.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text, encoding="utf-8")
    meta = extract_abc_metadata(text)
    return {"name": dest.relative_to(root).as_posix(), "meta": meta, "badge": _format_abc_meta_badge(meta)}


def _register_http_routes() -> None:
    """Register dedicated ComfyUI endpoints for .abc upload/info and live token-bundle refresh."""
    try:
        from aiohttp import web
        import folder_paths
        from server import PromptServer
    except Exception:
        return

    server = getattr(PromptServer, "instance", None)
    if server is None or getattr(server, "_ace_token_lab_routes", False):
        return
    server._ace_token_lab_routes = True

    @server.routes.post("/ace_flash_token_lab/upload_abc")
    async def upload_abc_route(request):
        try:
            post = await request.post()
            upload = post.get("file") or post.get("image")
            if upload is None or not hasattr(upload, "file"):
                return web.json_response({"error": "No file uploaded."}, status=400)
            data = upload.file.read(5 * 1024 * 1024 + 1)
            if len(data) > 5 * 1024 * 1024:
                return web.json_response({"error": "ABC file exceeds 5 MB limit."}, status=413)
            payload = _save_uploaded_abc(
                getattr(upload, "filename", "score.abc"), data, Path(folder_paths.get_input_directory())
            )
            return web.json_response(payload)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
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
            meta = extract_abc_metadata(path.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff"))
            return web.json_response({"meta": meta, "badge": _format_abc_meta_badge(meta)})
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=500)

    @server.routes.get("/ace_flash_token_lab/list_tokens")
    async def list_tokens_route(_request):
        return web.json_response({"files": _list_saved_token_bundles()})

    @server.routes.get("/ace_flash_token_lab/token_info")
    async def token_info_route(request):
        rel = (request.query.get("name") or "").strip()
        if not rel or rel == "(none)":
            return web.json_response({"badge": "", "has_latent": False, "seconds": 0.0, "lyrics": "", "caption": ""})
        try:
            path = _resolve_take_path(rel)
            if not path.is_file():
                return web.json_response({"badge": "Song/take not found", "has_latent": False}, status=404)
            return web.json_response(summarize_bundle_info(path))
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=500)

    @server.routes.post("/ace_flash_token_lab/upload_song")
    async def upload_song_route(request):
        """Upload a previously-saved `.flac` song (with embedded take) or `.acetok.json` into input/ace_songs/."""
        try:
            import json

            post = await request.post()
            upload = post.get("file")
            if upload is None or not hasattr(upload, "file"):
                return web.json_response({"error": "No file uploaded."}, status=400)
            raw_name = Path(getattr(upload, "filename", "song.flac")).name
            safe_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", raw_name).strip(" .") or "song.flac"
            data = upload.file.read(96 * 1024 * 1024 + 1)
            if len(data) > 96 * 1024 * 1024:
                return web.json_response({"error": "Uploaded song exceeds 96 MB limit."}, status=413)

            low = safe_name.lower()
            if low.endswith(".flac"):
                bundle, has_latent = extract_take_from_flac_bytes(data, load_latent=False)
            elif low.endswith(".json"):
                if not low.endswith(".acetok.json"):
                    safe_name = safe_name[:-5] + ".acetok.json"
                bundle = validate_token_bundle(json.loads(data.decode("utf-8")))
                has_latent = False
            else:
                return web.json_response(
                    {"error": "Please upload a .flac song saved with 'ACE Flash · Save Song (FLAC)' or a .acetok.json file."},
                    status=400,
                )

            dest_dir = (Path(folder_paths.get_input_directory()).resolve() / "ace_songs").resolve()
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = (dest_dir / safe_name).resolve()
            if not dest.is_relative_to(dest_dir):
                return web.json_response({"error": "Invalid filename."}, status=400)
            dest.write_bytes(data)

            info = summarize_bundle_dict(bundle, has_latent=bool(has_latent))
            info["name"] = _UPLOADED_TAKE_PREFIX + dest.relative_to(dest_dir).as_posix()
            return web.json_response(info)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=500)

    @server.routes.post("/ace_flash_token_lab/inspect_song_settings")
    async def inspect_song_settings_route(request):
        """Read generation settings directly from an uploaded `.flac` or `.acetok.json` without saving or using it as input."""
        try:
            import json

            post = await request.post()
            upload = post.get("file")
            if upload is None or not hasattr(upload, "file"):
                return web.json_response({"error": "No file uploaded."}, status=400)
            raw_name = Path(getattr(upload, "filename", "song.flac")).name
            data = upload.file.read(96 * 1024 * 1024 + 1)
            if len(data) > 96 * 1024 * 1024:
                return web.json_response({"error": "File exceeds 96 MB limit."}, status=413)

            if raw_name.lower().endswith(".flac") or data[:4] == b"fLaC":
                bundle, has_latent = extract_take_from_flac_bytes(data, load_latent=False)
            else:
                bundle = validate_token_bundle(json.loads(data.decode("utf-8")))
                has_latent = False

            info = summarize_bundle_dict(bundle, has_latent=bool(has_latent))
            info["filename"] = raw_name
            return web.json_response(info)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=500)


_register_http_routes()


NODE_CLASS_MAPPINGS = {
    "ACEFlashGuidedGenerator": ACEFlashGuidedGenerator,
    "ACEFlashAdvancedOptions": ACEFlashAdvancedOptions,
    "ACEFlashLoadABCFile": ACEFlashLoadABCFile,
    "ACEFlashABCTools": ACEFlashABCTools,
    "ACEFlashSaveABCFile": ACEFlashSaveABCFile,
    "ACEFlashSaveSong": ACEFlashSaveSong,
    "ACEFlashSaveTokenBundle": ACEFlashSaveTokenBundle,
    "ACEFlashLoadTokenBundle": ACEFlashLoadTokenBundle,
    "ACEFlashReconditionTokens": ACEFlashReconditionTokens,
    "ACEFlashSectionRepaint": ACEFlashSectionRepaint,
    "ACEFlashHissyfilter": ACEFlashHissyfilter,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ACEFlashGuidedGenerator": "ACE Flash · Guided Music Generator",
    "ACEFlashAdvancedOptions": "ACE Flash · Advanced Options",
    "ACEFlashLoadABCFile": "ACE Flash · Load ABC File",
    "ACEFlashABCTools": "ACE Flash · ABC Score Tools",
    "ACEFlashSaveABCFile": "ACE Flash · Save ABC File",
    "ACEFlashSaveSong": "ACE Flash · Save Song (FLAC)",
    "ACEFlashSaveTokenBundle": "ACE Flash · Save Token Bundle (Legacy)",
    "ACEFlashLoadTokenBundle": "ACE Flash · Load Song / Take",
    "ACEFlashReconditionTokens": "ACE Flash · Recondition Frozen Tokens (DiT)",
    "ACEFlashSectionRepaint": "ACE Flash · Section Repaint / Extend",
    "ACEFlashHissyfilter": "ACE Flash · Hissyfilter (Post-Filter)",
}
