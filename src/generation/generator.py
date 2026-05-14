# Fix generator.py — remove the .to() call after quantized model loading
# generator_fix = 
# RAG Generator — Phi-3 Mini with 4-bit quantization.

import time
import torch
from typing import List, Tuple, Dict, Any
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from src.ingestion.pdf_loader import Document
from src.generation.prompt_builder import build_phi3_prompt

import logging
logger = logging.getLogger(__name__)

MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"


class RAGGenerator:
    def __init__(self, use_4bit: bool = True, token: str = None):
        import os
        token = token or os.environ.get("HF_TOKEN")

        quant_config = None
        if use_4bit:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME, trust_remote_code=True, token=token
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load model — device_map="auto" handles placement
        # Never call .to() on a quantized model
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            quantization_config=quant_config,
            device_map="auto",
            trust_remote_code=True,
            token=token,
            low_cpu_mem_usage=True,
        )
        self.model.eval()
        self._device = next(self.model.parameters()).device
        logger.info(f"Generator ready on {self._device}")

    @torch.inference_mode()
    def generate(
        self,
        query: str,
        retrieved_docs: List[Tuple[Document, float]],
        max_new_tokens: int = 300,
        temperature: float = 0.1,
    ) -> Dict[str, Any]:
        prompt = build_phi3_prompt(query, retrieved_docs)
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=3500,
        )
        input_ids  = inputs["input_ids"].to(self._device)
        attn_mask  = inputs["attention_mask"].to(self._device)
        prompt_len = input_ids.shape[1]

        t0 = time.perf_counter()
        outputs = self.model.generate(
            input_ids=input_ids,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        latency_ms = (time.perf_counter() - t0) * 1000

        answer = self.tokenizer.decode(
            outputs[0][prompt_len:], skip_special_tokens=True
        ).strip()
        sources = list({f"{doc.source} (p.{doc.page})" for doc, _ in retrieved_docs})

        return {
            "answer": answer,
            "sources": sources,
            "num_sources": len(retrieved_docs),
            "tokens_generated": outputs.shape[1] - prompt_len,
            "latency_ms": round(latency_ms, 2),
        }
'''

with open('src/generation/generator.py', 'w') as f:
    f.write(generator_fix)

print("✅ generator.py patched")