"""
LLM generator — loads Phi-3 Mini in 4-bit and generates answers
from the retrieved context.
"""
import time
import torch
from typing import List, Tuple, Dict, Any
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from src.ingestion.pdf_loader import Document
from src.generation.prompt_builder import build_phi3_prompt
from src.utils import get_logger

logger = get_logger(__name__)

MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"


class RAGGenerator:
    """
    Wraps Phi-3 Mini for RAG generation.
    Low temperature (0.1) for factual, grounded answers.
    """

    def __init__(self, use_4bit: bool = True):
        logger.info(f"Loading LLM: {MODEL_NAME}")
        quant_config = None
        if use_4bit:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            quantization_config=quant_config,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model.eval()
        logger.info("LLM ready for generation")

    @torch.inference_mode()
    def generate(
        self,
        query: str,
        retrieved_docs: List[Tuple[Document, float]],
        max_new_tokens: int = 512,
        temperature: float = 0.1,
    ) -> Dict[str, Any]:
        """
        Generate an answer given a query and retrieved context.
        Returns dict with answer, sources, latency, token count.
        """
        prompt = build_phi3_prompt(query, retrieved_docs)
        inputs = self.tokenizer(prompt, return_tensors="pt",
                                truncation=True, max_length=3800).to(self.model.device)
        prompt_len = inputs["input_ids"].shape[1]

        t0 = time.perf_counter()
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        latency_ms = (time.perf_counter() - t0) * 1000

        answer_ids = outputs[0][prompt_len:]
        answer     = self.tokenizer.decode(answer_ids, skip_special_tokens=True).strip()

        sources = list({f"{doc.source} (p.{doc.page})" for doc, _ in retrieved_docs})

        return {
            "answer":         answer,
            "sources":        sources,
            "num_sources":    len(retrieved_docs),
            "tokens_generated": len(answer_ids),
            "latency_ms":     round(latency_ms, 2),
        }
