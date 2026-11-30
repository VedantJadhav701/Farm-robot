"""
System 2: Deliberative Cognitive Brain (SLM Supervisor)
=======================================================
Runs at 1-2 Hz on edge hardware (Qwen2.5-1.5B / 3B) or cloud MI300X.
Supports three backends (auto-selected in priority order):
  1. 'transformers' — Local HF copy of the MI300X fine-tune (models/system2_pomegranate_3b)
  2. 'ollama'       — Local Ollama chat API serving the Q4_K_M GGUF of that fine-tune
                       (FINETUNED_SLM_MODEL); base / non-fine-tuned models are refused
  3. 'rule_fallback'— Deterministic keyword + safety-gate parser (zero-dependency)

Regardless of backend, deterministic hardware safety gates ALWAYS enforce:
  - Crop MUST be verified as Pomegranate
  - Confidence MUST meet min_confidence
  - Dose volume MUST stay within [10.0, 500.0] mL
"""

import json
import logging
import re
import time
import urllib.request
import urllib.error
from pathlib import Path
from typing import Optional, Tuple

from pydantic import BaseModel, Field, field_validator
from src.perception.pomegranate_detector import CropDetectionResult

logger = logging.getLogger(__name__)

SAFETY_MIN_CONF = 0.80

# Pomegranate DSLM v2 (MI300X full fine-tune of Qwen2.5-1.5B), Q8_0 GGUF in Ollama; the only
# quantization verified 420/420 on runtime decisions (HF: pomegranate_dslm/)
FINETUNED_SLM_MODEL = "pomegranate-dslm:1.5b-q8_0"
FINETUNED_HF_DIR = "models/system2_pomegranate_3b"
# Longest decision_v2 training reply is ~170 tokens; leave headroom so JSON is never truncated
SLM_MAX_NEW_TOKENS = 320


class OperatorIntent(BaseModel):
    command_text: str
    target_crop: str = "pomegranate"
    dose_volume_ml: float = Field(default=100.0, ge=10.0, le=500.0)
    min_confidence: float = Field(default=0.85, ge=0.5, le=1.0)
    action_type: str = "fertilize"

    @field_validator("min_confidence")
    @classmethod
    def _enforce_safety_floor(cls, v: float) -> float:
        return max(SAFETY_MIN_CONF, v)


class DosingAuthorization(BaseModel):
    authorized: bool
    dose_volume_ml: float
    pulse_duration_seconds: float
    target_coordinates_m: Tuple[float, float, float]
    decision_reasoning: str
    crop_verified: bool
    confidence_score: float
    slm_backend: str = "rule_fallback"
    issued_at: float = Field(default_factory=time.monotonic)
    frame_id: int = 0
    tree_id: Optional[int] = None

    def is_valid(self, tree_id: Optional[int] = None, ttl_s: float = 2.0) -> bool:
        """Check whether authorization is still fresh and bound to the active tree."""
        if not self.authorized:
            return False
        if tree_id is not None and self.tree_id != tree_id:
            return False
        return (time.monotonic() - self.issued_at) <= ttl_s


SYSTEM_PROMPT_INTENT = (
    "You are the System 2 Cognitive Brain of an autonomous pomegranate orchard robot. "
    "Parse the farmer's command into strict JSON with keys: "
    '{"target_crop": str, "dose_volume_ml": float (10..500), '
    '"min_confidence": float (0.80..1.0), "action_type": str}. '
    "Return ONLY valid JSON."
)

SYSTEM_PROMPT_DECISION = (
    "You are the System 2 Agricultural Safety Supervisor. Given operator intent and "
    "System 1 YOLO vision JSON, decide whether to authorize liquid fertilizer dosing. "
    "NEVER authorize if is_pomegranate is false or confidence < min_confidence. "
    'Return ONLY JSON: {"authorized": bool, "reasoning": str}.'
)


class LLMBrainSupervisor:
    def __init__(
        self,
        pump_flow_rate_ml_per_sec: float = 250.0,
        backend: str = "auto",
        ollama_model: str = FINETUNED_SLM_MODEL,
        ollama_url: str = "http://localhost:11434/api/generate",
        hf_model_or_adapter: Optional[str] = None,
        require_llm: bool = False,
    ):
        self.flow_rate_ml_s = pump_flow_rate_ml_per_sec
        self.ollama_model = ollama_model
        self.ollama_url = ollama_url
        self.ollama_chat_url = ollama_url.replace("/api/generate", "/api/chat")
        self.require_llm = require_llm
        self.hf_pipe = None
        self.backend = self._resolve_backend(backend, hf_model_or_adapter)

    def _resolve_backend(self, requested: str, hf_path: Optional[str]) -> str:
        # 1. Explicit or auto-discovered HF / LoRA model
        if requested in ("auto", "transformers"):
            candidate = hf_path or (
                FINETUNED_HF_DIR if Path(FINETUNED_HF_DIR).exists() else None
            )
            if candidate and Path(candidate).exists():
                if self._init_hf(candidate):
                    return "transformers"

        # 2. Ollama local server check
        if requested in ("auto", "ollama"):
            if self._check_ollama():
                if self.require_llm and "pomegranate" not in self.ollama_model:
                    raise RuntimeError(
                        f"System 2 model '{self.ollama_model}' is not the pomegranate fine-tune; "
                        f"only {FINETUNED_SLM_MODEL} is allowed when require_llm=True."
                    )
                if self.require_llm and not self._ollama_has_model():
                    raise RuntimeError(
                        f"Fine-tuned System 2 model '{self.ollama_model}' is not registered in Ollama "
                        "(run scripts/slm/register_ollama.ps1)."
                    )
                return "ollama"

        # 3. Deterministic fallback — forbidden when require_llm=True (simulation/production)
        if self.require_llm or requested not in ("auto", "rule_fallback"):
            raise RuntimeError(
                f"Required System 2 LLM backend is unavailable (requested={requested}). "
                "rule_fallback is disabled in simulation; start Ollama or provide an HF model."
            )
        logger.warning(
            "[System 2] Neither 'transformers' nor 'ollama' backend is available "
            "(requested=%s). Falling back to 'rule_fallback'.",
            requested,
        )
        return "rule_fallback"

    def _init_hf(self, model_path: str) -> bool:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

            tok = AutoTokenizer.from_pretrained(model_path)
            mdl = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
            )
            self.hf_pipe = pipeline("text-generation", model=mdl, tokenizer=tok)
            logger.info(f"[System 2] Loaded HF SLM from {model_path}")
            return True
        except Exception as e:
            logger.warning(f"[System 2] HF SLM load failed ({e}), falling back.")
            return False

    def _ollama_tags(self) -> Optional[set]:
        """Registered model names, or None if Ollama is unreachable. /api/tags takes 1-2.5 s on a
        loaded laptop with many models, so use a generous timeout and retry before failing closed."""
        tags_url = self.ollama_url.replace("/api/generate", "/api/tags")
        for attempt in range(3):
            try:
                with urllib.request.urlopen(tags_url, timeout=10.0) as resp:
                    return {m.get("name", "") for m in json.loads(resp.read().decode("utf-8")).get("models", [])}
            except Exception:
                if attempt < 2:
                    time.sleep(1.0)
        return None

    def _check_ollama(self) -> bool:
        return self._ollama_tags() is not None

    def _ollama_has_model(self) -> bool:
        names = self._ollama_tags()
        want = self.ollama_model if ":" in self.ollama_model else f"{self.ollama_model}:latest"
        return names is not None and want in names

    def query_text(self, system_prompt: str, user_prompt: str) -> Optional[str]:
        """Free-text answer (farmer Q&A with retrieved passages; prompts are ~1.3k tokens)."""
        return self._query_slm(system_prompt, user_prompt, json_mode=False, num_predict=400,
                               num_ctx=4096, timeout_s=90.0)

    def _query_slm(self, system_prompt: str, user_prompt: str, json_mode: bool = True,
                   num_predict: int = SLM_MAX_NEW_TOKENS, num_ctx: Optional[int] = None,
                   timeout_s: float = 15.0) -> Optional[str]:
        if self.backend == "transformers" and self.hf_pipe is not None:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            out = self.hf_pipe(messages, max_new_tokens=num_predict, do_sample=False)
            return out[0]["generated_text"][-1]["content"]

        if self.backend == "ollama":
            # Chat API so the Qwen2.5 chat template matches the fine-tune's system/user roles
            body = {
                "model": self.ollama_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": num_predict},
            }
            if json_mode:
                body["format"] = "json"
            if num_ctx:
                body["options"]["num_ctx"] = num_ctx
            payload = json.dumps(body).encode("utf-8")
            req = urllib.request.Request(
                self.ollama_chat_url,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    return data.get("message", {}).get("content", "")
            except Exception as e:
                if self.require_llm:
                    raise RuntimeError(f"Ollama query failed ({e}); rule_fallback is disabled.") from e
                logger.warning(f"Ollama query failed ({e}); using rule fallback.")
                return None
        return None

    @staticmethod
    def _extract_json(text: Optional[str]) -> Optional[dict]:
        if not text:
            return None
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None

    def parse_operator_command(self, raw_text: str) -> OperatorIntent:
        """Translates farmer speech/text into validated mission constraints."""
        if self.backend != "rule_fallback":
            slm_raw = self._query_slm(SYSTEM_PROMPT_INTENT, raw_text)
            parsed = self._extract_json(slm_raw)
            if parsed:
                try:
                    dose = float(parsed.get("dose_volume_ml", 100.0))
                    dose = max(10.0, min(500.0, dose))
                    conf = float(parsed.get("min_confidence", 0.85))
                    conf = max(0.80, min(1.0, conf))  # Hard safety floor: never drop below 0.80
                    return OperatorIntent(
                        command_text=raw_text,
                        target_crop=str(parsed.get("target_crop", "pomegranate")).lower(),
                        dose_volume_ml=dose,
                        min_confidence=conf,
                        action_type=str(parsed.get("action_type", "fertilize")),
                    )
                except Exception:
                    pass

        # Deterministic fallback parser
        text_lower = raw_text.lower()
        dose = 100.0
        for w in text_lower.split():
            clean = w.strip(".,!?")
            if clean.isdigit():
                val = float(clean)
                if 10.0 <= val <= 500.0:
                    dose = val
            elif clean.endswith("ml") and clean[:-2].isdigit():
                val = float(clean[:-2])
                if 10.0 <= val <= 500.0:
                    dose = val

        return OperatorIntent(
            command_text=raw_text,
            target_crop="pomegranate",
            dose_volume_ml=dose,
            min_confidence=0.85,
        )

    def evaluate_dosing_decision(
        self,
        intent: OperatorIntent,
        vision_result: CropDetectionResult,
        tree_id: Optional[int] = None,
        frame_id: int = 0,
    ) -> DosingAuthorization:
        """
        Cognitive decision gate with hard safety invariants:
        1. Rejects dosing if target crop intent is not pomegranate or crop is not verified.
        2. Rejects dosing if vision confidence < min_confidence (>= 0.80 floor).
        3. Optionally enriches reasoning via System 2 SLM.
        4. Calculates exact solenoid pulse duration: T = Volume / FlowRate.
        """
        # Hard Safety Gate 1: Crop Identity & Intent
        if intent.target_crop != "pomegranate" or not vision_result.is_pomegranate:
            return DosingAuthorization(
                authorized=False,
                dose_volume_ml=0.0,
                pulse_duration_seconds=0.0,
                target_coordinates_m=(0.0, 0.0, 0.0),
                decision_reasoning=(
                    f"ABORTED: Target is not confirmed as {intent.target_crop}. "
                    f"Detected: '{vision_result.species_name}'."
                ),
                crop_verified=False,
                confidence_score=vision_result.confidence,
                slm_backend=self.backend,
                frame_id=frame_id,
                tree_id=tree_id,
            )

        # Hard Safety Gate 2: Confidence Threshold
        eff_min_conf = max(SAFETY_MIN_CONF, intent.min_confidence)
        if vision_result.confidence < eff_min_conf:
            return DosingAuthorization(
                authorized=False,
                dose_volume_ml=0.0,
                pulse_duration_seconds=0.0,
                target_coordinates_m=(0.0, 0.0, 0.0),
                decision_reasoning=(
                    f"ABORTED: Vision confidence ({vision_result.confidence:.2f}) "
                    f"below threshold ({eff_min_conf:.2f})."
                ),
                crop_verified=True,
                confidence_score=vision_result.confidence,
                slm_backend=self.backend,
                frame_id=frame_id,
                tree_id=tree_id,
            )

        # Optional SLM supervision check (can veto on semantic grounds, never override a reject)
        slm_note = ""
        if self.backend != "rule_fallback":
            vision_json = (
                vision_result.to_system2_json()
                if hasattr(vision_result, "to_system2_json")
                else vision_result.model_dump_json()
            )
            prompt = f"Intent: {intent.model_dump_json()}\nVision: {vision_json}"
            slm_parsed = self._extract_json(self._query_slm(SYSTEM_PROMPT_DECISION, prompt))
            if not slm_parsed or not isinstance(slm_parsed.get("authorized"), bool):
                # Fail closed: an unreadable System 2 answer is never treated as approval
                return DosingAuthorization(
                    authorized=False,
                    dose_volume_ml=0.0,
                    pulse_duration_seconds=0.0,
                    target_coordinates_m=(0.0, 0.0, 0.0),
                    decision_reasoning="SLM_INVALID_OUTPUT: System 2 reply missing or not valid decision JSON.",
                    crop_verified=True,
                    confidence_score=vision_result.confidence,
                    slm_backend=self.backend,
                    frame_id=frame_id,
                    tree_id=tree_id,
                )
            if slm_parsed:
                if slm_parsed.get("authorized") is False:
                    return DosingAuthorization(
                        authorized=False,
                        dose_volume_ml=0.0,
                        pulse_duration_seconds=0.0,
                        target_coordinates_m=(0.0, 0.0, 0.0),
                        decision_reasoning=f"SLM VETO: {slm_parsed.get('reasoning', 'Unsafe condition')}",
                        crop_verified=True,
                        confidence_score=vision_result.confidence,
                        slm_backend=self.backend,
                        frame_id=frame_id,
                        tree_id=tree_id,
                    )
                if slm_parsed.get("reasoning"):
                    slm_note = f" | SLM: {slm_parsed['reasoning']}"

        pulse_duration = intent.dose_volume_ml / self.flow_rate_ml_s
        weed_note = " (weeds noted near base)" if vision_result.weeds_present_at_base else ""

        return DosingAuthorization(
            authorized=True,
            dose_volume_ml=intent.dose_volume_ml,
            pulse_duration_seconds=round(pulse_duration, 3),
            target_coordinates_m=vision_result.target_3d_offset_m,
            decision_reasoning=(
                f"AUTHORIZED: Verified {vision_result.species_name} with "
                f"{vision_result.confidence * 100:.1f}% confidence. "
                f"Dispensing {intent.dose_volume_ml} mL over {pulse_duration:.3f}s"
                f"{weed_note}.{slm_note}"
            ),
            crop_verified=True,
            confidence_score=vision_result.confidence,
            slm_backend=self.backend,
            frame_id=frame_id,
            tree_id=tree_id,
        )
