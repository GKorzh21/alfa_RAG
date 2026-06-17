# -*- coding: utf-8 -*-
"""Local LLM answer generation grounded on retrieved contexts."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from config import CONFIG

# CJK / fullwidth ranges: Qwen occasionally code-switches to Chinese.
_CJK = re.compile(r"[　-鿿가-힯＀-￯]")


@dataclass
class GenerationResult:
    answer: str
    contexts: list[str]
    augmented_prompt: str


def _postprocess(text: str, fallback: str) -> str:
    """Clean a raw model answer; collapse refusals to the exact fallback."""
    text = " ".join(text.replace("\r", " ").split()).strip()
    # drop anything from the first leaked CJK character onward
    m = _CJK.search(text)
    if m:
        text = text[: m.start()].strip().rstrip(":：,.;-—")
    low = text.lower()
    if (
        not text
        or "нет информации, чтобы ответить" in low
        or low.startswith(("не могу", "cannot", "can't"))
    ):
        return fallback
    return text


class RAGGenerator:
    """Wrap a causal LM and turn (query, contexts) into a grounded answer."""

    def __init__(self, model_name: str | None = None, load_in_4bit: bool | None = None) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        cfg = CONFIG.generation
        self.cfg = cfg
        self.model_name = model_name or cfg.model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        use_4bit = cfg.load_in_4bit if load_in_4bit is None else load_in_4bit

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        kwargs: dict = {"torch_dtype": torch.float16}
        if use_4bit and self.device == "cuda":
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            kwargs["device_map"] = {"": 0}
        else:
            kwargs["device_map"] = {"": self.device}

        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)
        self.model.eval()

    # ------------------------------------------------------------------ #
    def _build_messages(self, query: str, contexts: Sequence[str]) -> list[dict]:
        joined = ""
        for i, ctx in enumerate(contexts, 1):
            block = f"[Фрагмент {i}]\n{ctx}\n\n"
            if len(joined) + len(block) > self.cfg.max_context_chars:
                break
            joined += block
        user = (
            f"Контекст:\n{joined}\n"
            f"Вопрос: {query}\n"
            f"Дай краткий ответ на русском языке, опираясь только на контекст."
        )
        return [
            {"role": "system", "content": self.cfg.system_prompt},
            {"role": "user", "content": user},
        ]

    def augment(self, query: str, contexts: Sequence[str]) -> str:
        messages = self._build_messages(query, contexts)
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    # ------------------------------------------------------------------ #
    def generate_batch(
        self, queries: Sequence[str], contexts_list: Sequence[Sequence[str]]
    ) -> list[str]:
        """Greedy batch generation. Empty contexts -> deterministic fallback."""
        import torch

        prompts: list[str] = []
        slots: list[int] = []          # indices that actually go to the model
        answers: list[str] = [self.cfg.fallback_answer] * len(queries)

        for i, (q, ctxs) in enumerate(zip(queries, contexts_list)):
            if not ctxs:
                continue
            prompts.append(self.augment(q, ctxs))
            slots.append(i)

        if not prompts:
            return answers

        enc = self.tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True, max_length=4096
        ).to(self.device)

        with torch.no_grad():
            out = self.model.generate(
                **enc,
                max_new_tokens=self.cfg.max_new_tokens,
                do_sample=False,
                num_beams=1,
                repetition_penalty=1.05,  # mild; high values make 7B code-switch
                pad_token_id=self.tokenizer.pad_token_id,
            )
        gen = out[:, enc["input_ids"].shape[1]:]
        decoded = self.tokenizer.batch_decode(gen, skip_special_tokens=True)

        for slot, raw in zip(slots, decoded):
            answers[slot] = _postprocess(raw, self.cfg.fallback_answer)

        # free per-batch GPU buffers so reserved memory doesn't creep up over
        # thousands of batches (the cause of the gradual slowdown / thrashing)
        del out, gen, enc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return answers

    def generate_answer(self, query: str, contexts: Sequence[str]) -> GenerationResult:
        answer = self.generate_batch([query], [contexts])[0]
        return GenerationResult(
            answer=answer,
            contexts=list(contexts),
            augmented_prompt=self.augment(query, contexts) if contexts else "",
        )


if __name__ == "__main__":
    gen = RAGGenerator()
    demo_ctx = [
        "Номер счёта состоит из 20 цифр. Узнать его можно в мобильном приложении "
        "Альфа-Банка в разделе реквизиты счёта, а также в интернет-банке."
    ]
    res = gen.generate_answer("Как узнать номер своего счёта?", demo_ctx)
    print("ANSWER:", res.answer)
