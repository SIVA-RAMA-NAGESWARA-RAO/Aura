from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from dataclasses import dataclass
from typing import AsyncIterator, Iterator

from .config import Settings

logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str = "stop"


class InferenceEngine:
    """Loads a quantized causal LM and runs generation.

    The implementation targets Qwen2.5-1.5B-Instruct but works with any
    Hugging Face causal LM that provides a chat template.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.model = None
        self.tokenizer = None
        self.device: str | None = None
        self._loaded = False
        self._load_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        """Load tokenizer and model. Safe to call once at startup."""
        if self._loaded:
            return
        with self._load_lock:
            if self._loaded:
                return
            self._load_model()

    def _load_model(self) -> None:
        if self.settings.demo_mode:
            logger.info("Demo mode enabled: skipping model load.")
            self.device = "demo"
            self._loaded = True
            return

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        model_id = self.settings.model_id
        logger.info("Loading tokenizer: %s", model_id)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

        quantization = self.settings.quantization
        dtype = self._resolve_dtype(torch)

        model_kwargs: dict = {
            "trust_remote_code": True,
        }

        if self.settings.device == "auto":
            model_kwargs["device_map"] = "auto"
        elif self.settings.device == "cpu":
            model_kwargs["device_map"] = {"": "cpu"}
        else:
            model_kwargs["device_map"] = {"": self.settings.device}

        if quantization == "4bit":
            logger.info("Loading model with 4-bit NF4 quantization (bitsandbytes).")
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
            model_kwargs["torch_dtype"] = dtype
        elif quantization == "8bit":
            logger.info("Loading model with 8-bit quantization (bitsandbytes).")
            model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            model_kwargs["torch_dtype"] = dtype
        else:
            logger.info("Loading model without quantization (dtype=%s).", dtype)
            model_kwargs["torch_dtype"] = dtype

        logger.info("Loading model: %s", model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
        self.model.eval()

        # Best-effort device label for health reporting.
        try:
            self.device = str(next(self.model.parameters()).device)
        except Exception:
            self.device = self.settings.device

        self._loaded = True
        logger.info("Model loaded on device=%s", self.device)

    def _resolve_dtype(self, torch):
        choice = self.settings.torch_dtype
        if choice == "float16":
            return torch.float16
        if choice == "bfloat16":
            return torch.bfloat16
        if choice == "float32":
            return torch.float32
        # auto
        if torch.cuda.is_available():
            # Prefer bfloat16 on modern GPUs, fall back to float16.
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
            return torch.float16
        return torch.float32

    def _resolve_generation_params(
        self,
        *,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        repetition_penalty: float | None = None,
    ) -> dict:
        return {
            "max_new_tokens": max_new_tokens or self.settings.default_max_new_tokens,
            "temperature": self.settings.default_temperature if temperature is None else temperature,
            "top_p": self.settings.default_top_p if top_p is None else top_p,
            "top_k": self.settings.default_top_k if top_k is None else top_k,
            "repetition_penalty": (
                self.settings.default_repetition_penalty if repetition_penalty is None else repetition_penalty
            ),
        }

    def generate(
        self,
        prompt_text: str,
        *,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        repetition_penalty: float | None = None,
    ) -> GenerationResult:
        """Synchronous generation. Run in a thread from async code."""
        params = self._resolve_generation_params(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
        )

        if self.settings.demo_mode:
            return self._demo_generate(prompt_text, params["max_new_tokens"])

        if not self._loaded or self.model is None or self.tokenizer is None:
            raise RuntimeError("Model is not loaded.")

        import torch

        inputs = self.tokenizer(prompt_text, return_tensors="pt")
        input_len = inputs["input_ids"].shape[-1]
        # Move to model device.
        target_device = next(self.model.parameters()).device
        inputs = {k: v.to(target_device) for k, v in inputs.items()}

        do_sample = params["temperature"] > 0
        gen_kwargs = {
            "max_new_tokens": params["max_new_tokens"],
            "do_sample": do_sample,
            "repetition_penalty": params["repetition_penalty"],
            "pad_token_id": self.tokenizer.eos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = max(params["temperature"], 1e-5)
            gen_kwargs["top_p"] = params["top_p"]
            if params["top_k"] > 0:
                gen_kwargs["top_k"] = params["top_k"]

        with torch.no_grad():
            output_ids = self.model.generate(**inputs, **gen_kwargs)

        generated_ids = output_ids[0][input_len:]
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        finish_reason = "stop"
        if len(generated_ids) >= params["max_new_tokens"]:
            # Heuristic: hit the token cap.
            finish_reason = "length"

        return GenerationResult(
            text=text,
            prompt_tokens=int(input_len),
            completion_tokens=int(len(generated_ids)),
            finish_reason=finish_reason,
        )

    def generate_stream(
        self,
        prompt_text: str,
        *,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        repetition_penalty: float | None = None,
    ) -> Iterator[str]:
        """Synchronous token-streaming generator. Run in a thread."""
        params = self._resolve_generation_params(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
        )

        if self.settings.demo_mode:
            yield from self._demo_stream(prompt_text)
            return

        if not self._loaded or self.model is None or self.tokenizer is None:
            raise RuntimeError("Model is not loaded.")

        import torch
        from transformers import TextIteratorStreamer

        inputs = self.tokenizer(prompt_text, return_tensors="pt")
        target_device = next(self.model.parameters()).device
        inputs = {k: v.to(target_device) for k, v in inputs.items()}

        do_sample = params["temperature"] > 0
        gen_kwargs = {
            **inputs,
            "max_new_tokens": params["max_new_tokens"],
            "do_sample": do_sample,
            "repetition_penalty": params["repetition_penalty"],
            "pad_token_id": self.tokenizer.eos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = max(params["temperature"], 1e-5)
            gen_kwargs["top_p"] = params["top_p"]
            if params["top_k"] > 0:
                gen_kwargs["top_k"] = params["top_k"]

        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        gen_kwargs["streamer"] = streamer

        thread = threading.Thread(target=self.model.generate, kwargs=gen_kwargs, daemon=True)
        thread.start()
        for chunk in streamer:
            if chunk:
                yield chunk
        thread.join(timeout=5)

    # ---------- demo mode ----------

    def _demo_generate(self, prompt_text: str, max_new_tokens: int) -> GenerationResult:
        """Deterministic mock generation for UI/dev without GPU."""
        # Extract the last user message in a cheap way.
        user_text = self._extract_last_user_message(prompt_text)
        reply = self._demo_reply(user_text)
        # Rough token estimate.
        prompt_tokens = max(1, len(prompt_text) // 4)
        completion_tokens = max(1, len(reply) // 4)
        return GenerationResult(
            text=reply,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            finish_reason="stop",
        )

    def _demo_stream(self, prompt_text: str) -> Iterator[str]:
        user_text = self._extract_last_user_message(prompt_text)
        reply = self._demo_reply(user_text)
        # Yield in small chunks to simulate streaming.
        chunk_size = 18
        for i in range(0, len(reply), chunk_size):
            yield reply[i : i + chunk_size]
            time.sleep(0.02)

    @staticmethod
    def _extract_last_user_message(prompt_text: str) -> str:
        # Best-effort extraction; works for both chat-template and plain prompts.
        markers = ["<|im_start|>user\n", "user\n", "User:"]
        last = prompt_text
        for m in markers:
            if m in prompt_text:
                last = prompt_text.rsplit(m, 1)[-1]
        for end in ("<|im_end|>", "<|im_start|>assistant"):
            if end in last:
                last = last.split(end)[0]
        return last.strip() or "Hello"

    @staticmethod
    def _demo_reply(user_text: str) -> str:
        return (
            "[Aura demo mode] I received your message: "
            f'"{user_text[:300]}".\n\n'
            "This is a mock response because AURA_DEMO_MODE is enabled. "
            "Deploy the backend on a GPU machine with AURA_DEMO_MODE=false and "
            "Qwen/Qwen2.5-1.5B-Instruct will be served with 4-bit quantization."
        )


async def run_in_thread(fn, *args, **kwargs):
    """Run a blocking inference function in a worker thread."""
    return await asyncio.to_thread(fn, *args, **kwargs)
