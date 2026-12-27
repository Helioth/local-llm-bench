#!/usr/bin/env python3
"""Dynamic estimate of the duration of a Local LLM Benchmark test."""
from __future__ import annotations

import math
import re
import statistics
import time
from typing import Callable


def _positive(value):
    try:
        number = float(value)
        return number if math.isfinite(number) and number > 0 else None
    except (TypeError, ValueError, OverflowError):
        return None


def _median(values, fallback):
    clean = [float(value) for value in values if _positive(value) is not None]
    return statistics.median(clean) if clean else fallback


def _record_bucket(record):
    if record.get("bucket"):
        return str(record["bucket"])
    phase = str(record.get("phase") or "")
    if phase == "speed":
        return f"speed/{record.get('name') or 'other'}"
    if phase in ("quality", "robust"):
        return f"{phase}/{record.get('cat') or 'other'}"
    if phase == "ctx":
        if str(record.get("name") or "").startswith("Warm-up"):
            return "ctx/warmup"
        return f"ctx/{record.get('size')}/{record.get('depth')}"
    return phase


class ProgressEstimator:
    """Weighs the plan in seconds and computes the remaining time again at each finished unit.

    The references come first from the measurements of the current model, then from the same
    categories on the other models, scaled to their measured rates. Failing that, a cautious
    initial rate is used until the first measurements.
    """

    def __init__(self, units, records=(), emit: Callable[[dict], None] | None = None):
        self.units = [dict(unit) for unit in units]
        self.by_key = {unit["key"]: unit for unit in self.units}
        if len(self.by_key) != len(self.units):
            raise ValueError("The identifiers of the progress units must be unique.")
        # Recorded measurements, without the technical steps (setup, warm-up, unloading…).
        self.measures = {unit["key"] for unit in self.units
                         if unit.get("kind") not in ("setup", "unload", "warmup", "analysis")}
        self.records = [dict(record) for record in records]
        self.emit_callback = emit
        self.completed: dict[str, dict] = {}
        self.current_key = None
        self.current_started = None
        self.current_estimate = 0.0
        self.session_started = time.monotonic()
        self.seed_elapsed = 0.0
        for record in self.records:
            key = record.get("key")
            if key in self.by_key:
                self.completed[str(key)] = record
                self.seed_elapsed += _positive(record.get("wall")) or 0.0
        self._last_event = None

    @staticmethod
    def _parameter_count(model):
        text = str(model or "").lower()
        match = re.search(r":\s*([0-9]+(?:\.[0-9]+)?)\s*b(?:$|[-_])", text)
        if match:
            return max(0.5, float(match.group(1)))
        match = re.search(r"(?:^|[-_])([0-9]+(?:\.[0-9]+)?)\s*b(?:$|[-_])", text)
        return max(0.5, float(match.group(1))) if match else 4.0

    def _measured_rates(self, model):
        samples = [r for r in self.records
                   if r.get("phase") == "speed" and r.get("model") == model
                   and r.get("name") not in ("cold",) and not r.get("error")]
        generation = _median([r.get("gen_tps") for r in samples], None)
        prompt = _median([r.get("prompt_tps") for r in samples], None)
        return generation, prompt

    def _rates(self, model):
        generation, prompt = self._measured_rates(model)
        if generation and prompt:
            return generation, prompt

        peers = []
        for candidate in {str(r.get("model") or "") for r in self.records
                          if r.get("phase") == "speed" and r.get("model")}:
            gen, pre = self._measured_rates(candidate)
            if gen and pre:
                peers.append((candidate, gen, pre))
        if peers:
            target_size = self._parameter_count(model)
            reference, gen, pre = min(
                peers, key=lambda item: abs(math.log(
                    self._parameter_count(item[0]) / target_size
                ))
            )
            # Before the model has been measured, the square-root law gives a gentle initial
            # extrapolation, corrected as soon as its own tests are in.
            scale = math.sqrt(self._parameter_count(reference) / target_size)
            return generation or gen * scale, prompt or pre * scale
        return generation or 8.0, prompt or 32.0

    def _duration_ratio(self, source_model, target_model, unit):
        source_gen, source_prompt = self._rates(source_model)
        target_gen, target_prompt = self._rates(target_model)
        prompt_tokens = max(0.0, float(unit.get("input_tokens", 0) or 0))
        output_tokens = max(1.0, float(unit.get("output_tokens", 1) or 1))
        source_s = prompt_tokens / source_prompt + output_tokens / source_gen
        target_s = prompt_tokens / target_prompt + output_tokens / target_gen
        if source_s <= 0:
            return 1.0
        return max(0.35, min(3.5, target_s / source_s))

    def _samples(self, unit, same_model):
        bucket = unit.get("bucket") or unit.get("phase")
        model = unit.get("model")
        values = []
        source_models = set()
        for record in self.records:
            if _record_bucket(record) != bucket:
                continue
            duration = _positive(record.get("wall"))
            if not duration or record.get("forfeit") or record.get("skipped"):
                continue
            if same_model and record.get("model") == model:
                values.append(duration)
            elif not same_model and record.get("model") and record.get("model") != model:
                values.append(duration)
                source_models.add(str(record.get("model")))
        if same_model:
            return values, None
        return values, sorted(source_models)

    def _thinking_output_tokens(self, model):
        """Tokens really emitted by this model in quality tests (thinking included).

        "robust": draws of campaigns older than LLB 1.10.0, still read when resuming.
        """
        return _median([r.get("eval_count") for r in self.records
                        if r.get("model") == model and r.get("phase") in ("quality", "robust")
                        and not r.get("error")], None)

    def estimate(self, unit):
        fixed = max(0.0, float(unit.get("fixed_s", 0) or 0))
        model = str(unit.get("model") or "")
        phase = unit.get("phase")
        input_tokens = max(0.0, float(unit.get("input_tokens", 0) or 0))
        output_tokens = max(1.0, float(unit.get("output_tokens", 1) or 1))
        thinking_tokens = self._thinking_output_tokens(model) if unit.get("thinking") else None
        if thinking_tokens:
            # The length of the thinking mostly depends on the model, not on the category:
            # from the first tests on, it replaces the initial estimate.
            output_tokens = max(1.0, thinking_tokens)

        own_samples, _ = self._samples(unit, True)
        if own_samples:
            sample = statistics.median(own_samples)
            # The model's own rates gain priority as the passes go by; the median observation is
            # damped towards the tokens/s calculation to avoid jumps caused by an unusual test.
            gen, prompt = self._rates(model)
            rate_estimate = fixed + 0.6 + input_tokens / prompt + output_tokens / gen
            return max(0.25, 0.72 * sample + 0.28 * rate_estimate)

        if thinking_tokens:
            gen, prompt = self._rates(model)
            return max(0.5, fixed + 0.8 + input_tokens / prompt + output_tokens / gen)

        peer_samples, peers = self._samples(unit, False)
        if peer_samples and peers:
            scaled = []
            for peer in peers:
                peer_values = [
                    _positive(r.get("wall")) for r in self.records
                    if _record_bucket(r) == (unit.get("bucket") or phase)
                    and str(r.get("model") or "") == peer
                    and _positive(r.get("wall"))
                ]
                if peer_values:
                    source = statistics.median(peer_values)
                    scaled.append(source * self._duration_ratio(peer, model, unit))
            if scaled:
                return max(0.25, fixed + statistics.median(scaled))

        gen, prompt = self._rates(model)
        if phase == "speed" and unit.get("kind") == "cold":
            load = max(4.0, self._parameter_count(model) * 1.8)
            return fixed + load + input_tokens / prompt + output_tokens / gen
        if unit.get("kind") == "warmup":
            return fixed + 0.7 + input_tokens / prompt + output_tokens / gen
        # Small fixed margin for the HTTP request, the loading and the grading.
        return max(0.5, fixed + 0.8 + input_tokens / prompt + output_tokens / gen)

    def _completed_seconds(self):
        total = 0.0
        for key, record in self.completed.items():
            observed = _positive(record.get("wall"))
            total += observed if observed else self.estimate(self.by_key[key])
        return total

    def _remaining_seconds(self):
        return sum(
            self.estimate(unit) for unit in self.units
            if unit["key"] not in self.completed and unit["key"] != self.current_key
        )

    def snapshot(self, state="update", **details):
        done = self._completed_seconds()
        remaining = self._remaining_seconds()
        active_elapsed = (
            max(0.0, time.monotonic() - self.current_started)
            if self.current_key and self.current_started is not None else 0.0
        )
        active_estimate = self.current_estimate if self.current_key else 0.0
        denominator = done + remaining + active_estimate
        numerator = done + min(active_elapsed, active_estimate)
        fraction = numerator / denominator if denominator > 0 else 1.0
        if self.current_key:
            fraction = min(0.995, fraction)
        else:
            fraction = min(1.0, fraction)
        elapsed = self.seed_elapsed + max(0.0, time.monotonic() - self.session_started)
        unit = self.by_key.get(self.current_key, {})
        event = {
            "state": state,
            "fraction": max(0.0, min(1.0, fraction)),
            "done_seconds": round(done, 2),
            "remaining_seconds": round(remaining, 2),
            "active_estimate_seconds": round(active_estimate, 2),
            "active_elapsed_seconds": round(active_elapsed, 2),
            "elapsed_seconds": round(elapsed, 2),
            "eta_seconds": round(max(0.0, remaining + active_estimate - active_elapsed), 2),
            "completed_units": len(self.completed),
            "total_units": len(self.units),
            "completed_measures": sum(key in self.measures for key in self.completed),
            "total_measures": len(self.measures),
            "stage": str(unit.get("phase") or ""),
            "model": str(unit.get("model") or ""),
            "unit": str(unit.get("label") or unit.get("key") or ""),
            **details,
        }
        self._last_event = event
        if self.emit_callback:
            self.emit_callback(event)
        return event

    def start(self, key):
        if key not in self.by_key:
            raise KeyError(f"Unknown progress unit: {key}")
        self.current_key = key
        self.current_started = time.monotonic()
        self.current_estimate = self.estimate(self.by_key[key])
        return self.snapshot("start")

    def finish(self, key, record=None, duration=None):
        if key not in self.by_key:
            return self.snapshot("update")
        item = self.by_key[key]
        measured = _positive(duration)
        if measured is None and record:
            measured = _positive(record.get("wall"))
        if measured is None:
            measured = max(0.1, time.monotonic() - self.current_started) if self.current_started else self.estimate(item)
        saved = dict(record or {})
        saved.setdefault("phase", item.get("phase"))
        saved.setdefault("model", item.get("model"))
        saved.setdefault("name", item.get("test_name") or item.get("label"))
        saved.setdefault("cat", item.get("category"))
        saved.setdefault("id", item.get("test_id"))
        saved.setdefault("bucket", item.get("bucket"))
        saved["wall"] = measured
        saved["key"] = key
        self.completed[key] = saved
        self.records.append(saved)
        self.current_key = None
        self.current_started = None
        self.current_estimate = 0.0
        return self.snapshot("complete")

    def emit_state(self, state, **details):
        """Emits a change of state; details (reason of a failure…) completes the event."""
        return self.snapshot(state, **details)
