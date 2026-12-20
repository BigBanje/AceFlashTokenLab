"""Musical token sampling, factored log-probability guidance, and telemetry for ACE Music V1 Flash.

Pure PyTorch + Python stdlib module (no ComfyUI imports) so every mathematical
intervention can be rigorously unit-tested and reproduced independently.

Key design principles:
1. Exact parity mode: `repetition_mode="native_exp"` with `score_guidance_scale=1.0`,
   `style_guidance_scale=0.0`, `min_p=0.0`, `temp_min == temp_max` reproduces
   ComfyUI's native `FlashLM.generate_stage(..., stage="music")` logit & sampling
   math bit-for-bit (given identical raw logits and RNG state).
2. Log-probability space guidance: contrasts are computed over `log_softmax`
   distributions (`log P_a - log P_b`), making them invariant to arbitrary
   per-stream DC logit offsets caused by different prefix lengths/prompts.
3. Adaptive Plausibility Constraint (APC): contrastive style / score extrapolation
   is masked to tokens plausible under the primary conditional distribution
   (`P_primary(v) >= apc_beta * max P_primary`), preventing low-probability
   off-manifold tail tokens from being amplified into static or vocal artifacts.
4. STOP-token protection: STOP logits (indices 0..n_stops-1 in the reduced
   music-head vocabulary) are anchored to the primary stream and excluded from
   contrastive extrapolation so guidance cannot trigger premature endings or
   runaway generation.
5. Musically informed repetition control: replaces or complements native
   exponential `penalty ** count` with shift-invariant additive frequency/presence
   penalties (with optional low-entropy sustain protection) and a motif-safe
   anti-stall detector targeting only consecutive runs and tight n-gram cycles.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional

import torch
import torch.nn.functional as F

FRAMES_PER_SECOND = 25
NUM_STOPS = 2
MUSIC_VOCAB_SIZE = 32768
REDUCED_VOCAB_SIZE = NUM_STOPS + MUSIC_VOCAB_SIZE  # [STOPS[0], STOPS[1], code_0..code_32767]


@dataclass(frozen=True)
class GuidanceScheduleConfig:
    """Temporal envelope for a guidance weight across 25 Hz music-token steps."""

    mode: str = "constant"  # constant | front_loaded | cosine_decay | section_ramp
    onset_seconds: float = 6.0  # front_loaded: full strength until onset_seconds
    decay_end_seconds: float = 14.0  # front_loaded: decays to floor_ratio by decay_end_seconds
    floor_ratio: float = 0.25  # residual fraction after decay (0.0 allows freeing auxiliary stream)
    ramp_start_seconds: float = 12.0  # section_ramp: transition start
    ramp_end_seconds: float = 20.0  # section_ramp: transition end

    def evaluate(self, step: int, total_steps: int, fps: int = FRAMES_PER_SECOND) -> float:
        """Return multiplier in [0.0, 1.0] for decode step `step` (0-based)."""
        t = step / float(max(1, fps))
        mode = self.mode
        if mode == "constant":
            return 1.0
        if mode == "front_loaded":
            onset = max(0.0, float(self.onset_seconds))
            end = max(onset, float(self.decay_end_seconds))
            floor = max(0.0, min(1.0, float(self.floor_ratio)))
            if t <= onset:
                return 1.0
            if end <= onset or t >= end:
                return floor
            u = (t - onset) / (end - onset)
            # Smooth cosine transition from 1.0 down to floor.
            return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * u))
        if mode == "cosine_decay":
            floor = max(0.0, min(1.0, float(self.floor_ratio)))
            u = min(1.0, max(0.0, step / float(max(1, total_steps - 1))))
            return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * u))
        if mode == "section_ramp":
            start = max(0.0, float(self.ramp_start_seconds))
            end = max(start, float(self.ramp_end_seconds))
            if t <= start:
                return 0.0
            if end <= start or t >= end:
                return 1.0
            u = (t - start) / (end - start)
            return 0.5 * (1.0 - math.cos(math.pi * u))
        raise ValueError(f"Unknown guidance schedule mode: {mode!r}")

    def permanently_zero_after(self, step: int, _total_steps: int = 0, fps: int = FRAMES_PER_SECOND) -> bool:
        """True if multiplier is 0.0 at `step` and for all remaining steps (safe to drop stream)."""
        if self.mode == "front_loaded" and self.floor_ratio <= 0.0:
            t = step / float(max(1, fps))
            return t >= max(self.onset_seconds, self.decay_end_seconds)
        return False


@dataclass(frozen=True)
class MusicalSamplerConfig:
    """Complete, serializable configuration for guided musical token sampling."""

    # Base truncation & temperature
    temperature: float = 1.0
    adaptive_temp: bool = False
    temp_min: float = 0.80
    temp_max: float = 1.15
    entropy_low: float = 1.2
    entropy_high: float = 4.5
    entropy_gamma: float = 1.0

    top_k: int = 100
    top_p: float = 0.95
    min_p: float = 0.0  # 0.0 disables min-p (native parity); recommended 0.03..0.08

    # Repetition control
    repetition_mode: str = "native_exp"  # native_exp | additive_capped | motif_safe_antistall | none
    penalty_window: int = 50
    repetition_penalty: float = 1.2  # used by native_exp
    presence_penalty: float = 0.25  # used by additive_capped (nats)
    frequency_penalty: float = 0.12  # used by additive_capped (nats per occurrence, capped)
    max_penalty_count: int = 6  # caps additive frequency buildup during sustained notes
    sustain_protect_prob: float = 0.65  # raw top-1 prob above which additive penalty attenuates
    sustain_protect_scale: float = 0.25  # residual penalty multiplier under sustain protection
    max_consecutive_repeat: int = 4  # motif_safe_antistall: run length before penalty engages
    antistall_strength: float = 1.2  # nats per extra consecutive token / cycle repeat
    antistall_max_period: int = 8  # checks exact short cycles of period 2..8

    # Factored multi-stream guidance
    score_guidance_scale: float = 1.0  # 1.0 = native primary stream; <1 loose inspiration; >1 strict lock
    score_apc_beta: float = 0.01  # APC plausibility floor when score_guidance_scale > 1.0
    style_guidance_scale: float = 0.0  # >0 boosts target caption vs negative/generic caption
    style_apc_beta: float = 0.05  # APC plausibility floor for contrastive style guidance
    style_schedule: GuidanceScheduleConfig = field(default_factory=GuidanceScheduleConfig)
    timeline_mix_schedule: Optional[GuidanceScheduleConfig] = None  # optional A->B caption crossfade

    # STOP token anchoring
    anchor_stops_to_primary: bool = True
    min_seconds_before_stop: float = 0.0  # optional guard against accidental ultra-short stops


class RepetitionTracker:
    """Tracks recent reduced-vocab music tokens for native, additive, and anti-stall penalties."""

    def __init__(self, vocab_size: int, window: int, max_history: int = 128, device: torch.device | str = "cpu"):
        self.vocab_size = int(vocab_size)
        self.window = max(0, int(window))
        self.device = torch.device(device)
        self.max_history = max(int(max_history), self.window + 16, 64)
        self.history: list[int] = []

        if self.window > 0:
            self.recent = torch.full((self.window,), self.vocab_size, device=self.device, dtype=torch.long)
            self.counts = torch.zeros((self.vocab_size + 1,), device=self.device, dtype=torch.long)
            self.cursor = 0
        else:
            self.recent = None
            self.counts = None
            self.cursor = 0

        self._native_scale_cache: tuple[float, torch.Tensor] | None = None

    def seed_from_music_codes(self, music_codes: list[int]) -> None:
        """Pre-populate repetition window from kept prefix codes (0..32767)."""
        for code in music_codes:
            self.update(int(code) + NUM_STOPS)

    def update(self, reduced_token_id: int) -> None:
        """Record a newly emitted token (in reduced vocab space 0..REDUCED_VOCAB_SIZE-1)."""
        tid = int(reduced_token_id)
        self.history.append(tid)
        if len(self.history) > self.max_history:
            del self.history[: len(self.history) - self.max_history]

        if self.window > 0 and self.recent is not None and self.counts is not None:
            slot = self.cursor % self.window
            old = int(self.recent[slot].item())
            self.counts[old] -= 1
            self.recent[slot] = tid
            self.counts[tid] += 1
            self.cursor += 1

    def consecutive_run_length(self) -> tuple[int, int]:
        """Return (last_token_id, consecutive_run_len) at the end of history."""
        if not self.history:
            return -1, 0
        last = self.history[-1]
        run = 1
        for idx in range(len(self.history) - 2, -1, -1):
            if self.history[idx] == last:
                run += 1
            else:
                break
        return last, run

    def detect_short_cycles(self, max_period: int = 8, min_repeats: int = 2) -> dict[int, int]:
        """Detect exact periodic loops at the tail of history.

        If the suffix contains `min_repeats` full copies of a length-p block (p in 2..max_period),
        returns `{predicted_next_token: repeat_count}` so an anti-stall penalty can break the loop
        without touching non-contiguous musical motifs from earlier bars.
        """
        n = len(self.history)
        flagged: dict[int, int] = {}
        if n < 4:
            return flagged
        hist = self.history
        for p in range(2, max_period + 1):
            if n < p * min_repeats:
                continue
            unit = hist[n - p :]
            repeats = 1
            pos = n - 2 * p
            while pos >= 0 and hist[pos : pos + p] == unit:
                repeats += 1
                pos -= p
            if repeats >= min_repeats:
                next_in_cycle = unit[0]
                flagged[next_in_cycle] = max(flagged.get(next_in_cycle, 0), repeats)
        return flagged

    def apply(
        self,
        logits: torch.Tensor,
        cfg: MusicalSamplerConfig,
        raw_top1_prob: float,
    ) -> torch.Tensor:
        """Apply configured repetition control to a 1D float32 logit vector (returns new/cloned tensor)."""
        mode = cfg.repetition_mode
        if mode == "none":
            return logits

        if mode == "native_exp":
            if self.window <= 0 or cfg.repetition_penalty == 1.0 or self.counts is None:
                return logits
            penalty = float(cfg.repetition_penalty)
            if self._native_scale_cache is None or self._native_scale_cache[0] != penalty:
                vals = [
                    penalty ** count
                    if penalty <= 1.0 or count * math.log2(penalty) < 128
                    else math.inf
                    for count in range(self.window + 1)
                ]
                self._native_scale_cache = (penalty, logits.new_tensor(vals))
            scales = self._native_scale_cache[1]
            scale = scales[self.counts[:-1]]
            return torch.where(logits < 0, logits * scale, logits / scale)

        if mode == "additive_capped":
            if self.window <= 0 or self.counts is None:
                return logits
            counts = self.counts[:-1]
            present = counts > 0
            if not present.any():
                return logits
            capped = counts.clamp_max(max(1, int(cfg.max_penalty_count))).to(logits.dtype)
            penalty_nats = present.to(logits.dtype) * float(cfg.presence_penalty) + capped * float(
                cfg.frequency_penalty
            )
            # Never penalize STOP tokens via music repetition counts.
            penalty_nats[:NUM_STOPS] = 0.0
            # Low-entropy sustain protection: when the model strongly wants a clean sustained/silent frame,
            # attenuate the penalty so we don't force off-manifold noise tokens into quiet passages.
            if raw_top1_prob >= cfg.sustain_protect_prob:
                attenuation = max(0.0, min(1.0, float(cfg.sustain_protect_scale)))
                penalty_nats = penalty_nats * attenuation
            return logits - penalty_nats

        if mode == "motif_safe_antistall":
            out = logits.clone()
            strength = float(cfg.antistall_strength)
            if strength <= 0.0:
                return out
            last_tok, run = self.consecutive_run_length()
            if last_tok >= NUM_STOPS and run >= max(1, int(cfg.max_consecutive_repeat)):
                excess = run - int(cfg.max_consecutive_repeat) + 1
                out[last_tok] -= strength * float(excess)
            cycles = self.detect_short_cycles(max_period=max(2, int(cfg.antistall_max_period)), min_repeats=2)
            for tok, repeats in cycles.items():
                if tok >= NUM_STOPS:
                    out[tok] -= strength * float(repeats)
            return out

        raise ValueError(f"Unknown repetition_mode: {mode!r}")


def _entropy_from_log_probs(log_probs: torch.Tensor) -> float:
    probs = log_probs.exp()
    ent = -(probs * log_probs.clamp_min(-1e9)).sum().item()
    return max(0.0, float(ent))


def compute_effective_temperature(raw_entropy: float, cfg: MusicalSamplerConfig) -> float:
    """Compute step temperature, optionally adapting to raw model entropy."""
    if not cfg.adaptive_temp:
        return float(cfg.temperature)
    h_lo = float(cfg.entropy_low)
    h_hi = max(h_lo + 1e-5, float(cfg.entropy_high))
    u = max(0.0, min(1.0, (raw_entropy - h_lo) / (h_hi - h_lo)))
    gamma = max(0.1, float(cfg.entropy_gamma))
    u = u ** gamma
    return float(cfg.temp_min) + (float(cfg.temp_max) - float(cfg.temp_min)) * u


def combine_guided_logits(
    primary_logits: torch.Tensor,
    *,
    score_base_logits: Optional[torch.Tensor] = None,
    style_neg_logits: Optional[torch.Tensor] = None,
    timeline_b_logits: Optional[torch.Tensor] = None,
    cfg: MusicalSamplerConfig,
    step: int,
    total_steps: int,
    fps: int = FRAMES_PER_SECOND,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combine up to 3 aligned streams in shift-invariant log-probability space with APC.

    All input tensors must have shape `(REDUCED_VOCAB_SIZE,)` and align to
    `[STOPS[0], STOPS[1], code_0 .. code_32767]`.

    Returns `(combined_logits, step_metrics)`.
    """
    primary_f32 = primary_logits.float()
    primary_logp = F.log_softmax(primary_f32, dim=-1)
    primary_probs = primary_logp.exp()
    raw_entropy = _entropy_from_log_probs(primary_logp)
    raw_top1_prob = float(primary_probs[NUM_STOPS:].max().item())

    metrics: dict[str, float] = {
        "raw_entropy": raw_entropy,
        "raw_top1_prob": raw_top1_prob,
        "score_alpha": float(cfg.score_guidance_scale),
        "style_gamma": 0.0,
        "timeline_alpha": 0.0,
        "native_logit_offset": 0.0,
    }

    # Fast path: no auxiliary streams active -> preserve raw primary logits untouched
    # so native_exp multiplicative penalty has bit-exact parity with ComfyUI!
    if score_base_logits is None and style_neg_logits is None and timeline_b_logits is None:
        return primary_f32, metrics

    # Work in log-probability space when combining streams to remove arbitrary DC shifts.
    combined = primary_logp.clone()
    p_max_music = primary_probs[NUM_STOPS:].max()

    # Optional timeline crossfade between primary (A) and timeline_b (B) captions.
    target_logp = primary_logp
    if timeline_b_logits is not None and cfg.timeline_mix_schedule is not None:
        alpha_t = cfg.timeline_mix_schedule.evaluate(step, total_steps, fps=fps)
        metrics["timeline_alpha"] = alpha_t
        if alpha_t > 0.0:
            b_logp = F.log_softmax(timeline_b_logits.float(), dim=-1)
            combined = (1.0 - alpha_t) * combined + alpha_t * b_logp
            target_logp = F.log_softmax(combined, dim=-1)
            # Update plausibility anchor to the blended distribution so APC respects B!
            primary_probs = target_logp.exp()
            p_max_music = primary_probs[NUM_STOPS:].max()

    # Factored Score Adherence Guidance:
    #   combined <- logP_base + alpha * (logP_score - logP_base)
    #             = combined + (alpha - 1.0) * (logP_score - logP_base)
    if score_base_logits is not None and abs(cfg.score_guidance_scale - 1.0) > 1e-6:
        alpha = float(cfg.score_guidance_scale)
        base_logp = F.log_softmax(score_base_logits.float(), dim=-1)
        delta_score = target_logp - base_logp
        if alpha > 1.0 and cfg.score_apc_beta > 0.0:
            # Extrapolation regime: restrict positive score boost to tokens plausible under target.
            plausible = primary_probs >= (float(cfg.score_apc_beta) * p_max_music)
            plausible[:NUM_STOPS] = True
            delta_score = torch.where(plausible, delta_score, delta_score.clamp_max(0.0))
        combined = combined + (alpha - 1.0) * delta_score

    # Contrastive Style / Anti-Generic Guidance (CAD with APC):
    #   combined <- combined + gamma(t) * (logP_target - logP_neg)  on V_head
    if style_neg_logits is not None and abs(cfg.style_guidance_scale) > 1e-6:
        sched_mult = cfg.style_schedule.evaluate(step, total_steps, fps=fps)
        gamma = float(cfg.style_guidance_scale) * sched_mult
        metrics["style_gamma"] = gamma
        if abs(gamma) > 1e-6:
            neg_logp = F.log_softmax(style_neg_logits.float(), dim=-1)
            delta_style = target_logp - neg_logp
            if cfg.style_apc_beta > 0.0:
                plausible = primary_probs >= (float(cfg.style_apc_beta) * p_max_music)
                plausible[:NUM_STOPS] = True
                # Outside V_head, disallow boosting implausible tail tokens.
                combined = torch.where(
                    plausible,
                    combined + gamma * delta_style,
                    combined + gamma * delta_style.clamp_max(0.0),
                )
            else:
                combined = combined + gamma * delta_style

    # STOP token anchoring: keep STOP logits faithful to primary stream (normalized log-prob scale).
    if cfg.anchor_stops_to_primary:
        combined[:NUM_STOPS] = primary_logp[:NUM_STOPS]

    # Record primary stream's logsumexp so non-shift-invariant penalties (native_exp) can operate
    # in raw-logit scale instead of all-negative log_softmax space (exact no-op for softmax/additive).
    metrics["native_logit_offset"] = float(torch.logsumexp(primary_f32, dim=-1).item())
    return combined, metrics


def sample_next_music_token(
    logits: torch.Tensor,
    cfg: MusicalSamplerConfig,
    tracker: RepetitionTracker,
    generator: torch.Generator,
    *,
    raw_entropy: float,
    raw_top1_prob: float,
    step: int,
    fps: int = FRAMES_PER_SECOND,
    native_logit_offset: float = 0.0,
) -> tuple[int, float, float]:
    """Apply repetition control, temperature, min-p, top-k, top-p and draw one reduced-vocab token.

    Returns `(reduced_token_id, effective_temp, chosen_prob_post_filter)`.
    """
    base_logits = logits.float()
    if cfg.repetition_mode == "native_exp" and native_logit_offset != 0.0:
        base_logits = base_logits + float(native_logit_offset)
    adj = tracker.apply(base_logits, cfg, raw_top1_prob=raw_top1_prob)

    if cfg.min_seconds_before_stop > 0.0 and (step / float(max(1, fps))) < cfg.min_seconds_before_stop:
        adj = adj.clone()
        adj[:NUM_STOPS] = float("-inf")

    eff_temp = compute_effective_temperature(raw_entropy, cfg)

    if eff_temp <= 0.0:
        tok = int(adj.argmax().item())
        return tok, 0.0, 1.0

    scaled = adj / eff_temp
    probs = F.softmax(scaled, dim=-1)

    # Min-P truncation (Nguyen et al., ICLR 2025): keep tokens >= min_p * p_max.
    if cfg.min_p > 0.0:
        p_max = probs.max()
        keep_minp = probs >= (float(cfg.min_p) * p_max)
        # Always guarantee the top-1 token survives even under numerical ties.
        top_idx = probs.argmax()
        keep_minp[top_idx] = True
        probs = probs * keep_minp

    # Top-K and Top-P (nucleus) truncation matching ComfyUI's exact cumulative rule.
    vocab = probs.numel()
    k = cfg.top_k if cfg.top_k > 0 else vocab
    k = min(k, vocab)
    p = cfg.top_p if cfg.top_p > 0.0 else 1.0

    values, order = probs.sort(descending=True, stable=True)
    top_vals = values[:k]
    top_order = order[:k]

    total_mass = values.sum()
    keep_topp = (top_vals.cumsum(0) - top_vals) < (p * total_mass)
    keep_topp[0] = True
    filtered_vals = top_vals * keep_topp
    mass = filtered_vals.sum()
    if mass <= 0.0 or not torch.isfinite(mass):
        tok = int(top_order[0].item())
        return tok, eff_temp, 1.0

    norm_vals = filtered_vals / mass
    choice_idx = int(torch.multinomial(norm_vals, 1, generator=generator).item())
    tok = int(top_order[choice_idx].item())
    chosen_prob = float(norm_vals[choice_idx].item())
    return tok, eff_temp, chosen_prob


@dataclass
class FrameTelemetry:
    """Compact per-frame diagnostic arrays collected during FlashLM music generation."""

    raw_entropy: list[float] = field(default_factory=list)
    raw_top1_prob: list[float] = field(default_factory=list)
    chosen_logp_primary: list[float] = field(default_factory=list)
    eff_temp: list[float] = field(default_factory=list)
    score_pmi: list[float] = field(default_factory=list)
    style_pmi: list[float] = field(default_factory=list)

    def record(
        self,
        *,
        chosen_reduced_id: int,
        primary_logits: torch.Tensor,
        score_base_logits: Optional[torch.Tensor],
        style_neg_logits: Optional[torch.Tensor],
        raw_entropy: float,
        raw_top1_prob: float,
        eff_temp: float,
    ) -> None:
        p_logp = F.log_softmax(primary_logits.float(), dim=-1)
        chosen_p = float(p_logp[chosen_reduced_id].item())
        self.raw_entropy.append(round(raw_entropy, 4))
        self.raw_top1_prob.append(round(raw_top1_prob, 4))
        self.chosen_logp_primary.append(round(chosen_p, 4))
        self.eff_temp.append(round(eff_temp, 4))

        if score_base_logits is not None:
            b_logp = F.log_softmax(score_base_logits.float(), dim=-1)
            self.score_pmi.append(round(chosen_p - float(b_logp[chosen_reduced_id].item()), 4))
        if style_neg_logits is not None:
            n_logp = F.log_softmax(style_neg_logits.float(), dim=-1)
            self.style_pmi.append(round(chosen_p - float(n_logp[chosen_reduced_id].item()), 4))

    def summarize(self, codes: list[int]) -> dict:
        """Compute scalar quality/screening indicators from the generated trajectory."""
        n = len(codes)
        if n == 0:
            return {"frames": 0}
        ent = self.raw_entropy
        nll = [-x for x in self.chosen_logp_primary]
        # Compute longest consecutive code run and unique-code ratio.
        max_run = 1
        cur_run = 1
        for a, b in zip(codes, codes[1:], strict=False):
            if a == b:
                cur_run += 1
                if cur_run > max_run:
                    max_run = cur_run
            else:
                cur_run = 1
        # Sliding 1-second (25-frame) max NLL burst -> flags potential static/glitch hotspots.
        win = min(25, len(nll))
        max_1s_nll = max(
            sum(nll[i : i + win]) / win for i in range(max(1, len(nll) - win + 1))
        ) if nll else 0.0
        # Fraction of low-entropy frames where chosen NLL exceeded 4.5 nats (penalty-forced tail pick).
        forced_tail = sum(
            1 for h, lp in zip(ent, self.chosen_logp_primary, strict=True) if h < 2.0 and (-lp) > 4.5
        )
        summary = {
            "frames": n,
            "seconds": round(n / float(FRAMES_PER_SECOND), 3),
            "unique_codes": len(set(codes)),
            "unique_ratio": round(len(set(codes)) / float(n), 4),
            "max_consecutive_run": max_run,
            "mean_entropy": round(sum(ent) / len(ent), 4) if ent else 0.0,
            "mean_nll": round(sum(nll) / len(nll), 4) if nll else 0.0,
            "max_1s_nll_burst": round(max_1s_nll, 4),
            "low_entropy_tail_picks": forced_tail,
            "mean_eff_temp": round(sum(self.eff_temp) / len(self.eff_temp), 4) if self.eff_temp else 0.0,
        }
        if self.score_pmi:
            summary["mean_score_pmi"] = round(sum(self.score_pmi) / len(self.score_pmi), 4)
        if self.style_pmi:
            summary["mean_style_pmi"] = round(sum(self.style_pmi) / len(self.style_pmi), 4)
        return summary

    def to_dict(self) -> dict:
        return {
            "raw_entropy": self.raw_entropy,
            "raw_top1_prob": self.raw_top1_prob,
            "chosen_logp_primary": self.chosen_logp_primary,
            "eff_temp": self.eff_temp,
            "score_pmi": self.score_pmi,
            "style_pmi": self.style_pmi,
        }
