#!/usr/bin/env python3
"""
vLLM inference for the hate dataset schema.

Default input:
  organized/llamafactory_data/test.json

This script expects a dataset shaped like the local source files:
  - sample
  - Video Title
  - Video URL
  - Publish Date
  - Video Category
  - Comment
  - H/NH
  - Target Group
  - Hate Category
  - explanation
"""

from __future__ import annotations

import ast
import gc
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import fire
from tqdm import tqdm
from transformers import AutoTokenizer

try:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    VLLM_AVAILABLE = True
except ImportError:
    VLLM_AVAILABLE = False
    print("vLLM is not available. Please install it with: pip install vllm")


@dataclass
class GenerationConfig:
    temperature: float = 0.95
    top_p: float = 0.7
    top_k: int = 50
    max_new_tokens: int = 1024
    repetition_penalty: float = 1.0
    seed: Optional[int] = None


SYSTEM_PROMPT = (
    "You are an expert at detecting and categorizing hate speech in Bangla text. "
    "Your task is to classify a given comment as hateful or not hateful. \n    \n"
    "Provide a clear explanation in Bangla & If the comment is hateful, also identify:\n"
    "        - The specific hate category (from the predefined list below),\n"
    "        - The target group (from the predefined list below).\n\n"
    "        HATE SPEECH CATEGORIES:\n"
    "        A. POLITICAL \n"
    "        B. RELIGIOUS \n"
    "        C. GENDER \n"
    "        D. PERSONAL OFFENSE \n"
    "        E. ABUSIVE/VIOLENCE \n"
    "        F. BODY SHAMING \n"
    "        G. ORIGIN\n\n"
    "        POTENTIAL TARGET GROUPS:\n"
    "        A. Male \n"
    "        B. Female \n"
    "        A. Group \n"
    "        D. Organization \n"
    "        E. Country \n"
    "        F. Religious \n"
    "        G. Politics\n        "
)


USER_TEMPLATE = """You are given a YouTube video comment along with its metadata.
Decide whether the comment is hateful or not.

Video Title: {video_title}
Video URL: {video_url}
Publish Date: {publish_date}
Video Category: {video_category}

Comment:
"{comment}"

Output ONLY valid JSON with keys:
- Hateful/Not Hateful
- Target Group
- Hate Category
- Explanation
"""


def get_device_count() -> int:
    try:
        import torch

        return torch.cuda.device_count()
    except ImportError:
        return 1


def load_json_dataset(file_path: str, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    with open(file_path, "r", encoding="utf-8") as f:
        content = json.load(f)

    if max_samples is not None:
        content = content[:max_samples]
    return content


def format_chat_template(tokenizer, messages: List[Dict[str, str]], add_generation_prompt: bool = True) -> str:
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(messages, add_generation_prompt=add_generation_prompt, tokenize=False)

    formatted = ""
    for message in messages:
        role = message.get("role", "user")
        content = message.get("content", "")
        formatted += f"{role}: {content}\n"
    if add_generation_prompt:
        formatted += "assistant: "
    return formatted


def make_prompt(tokenizer, data: List[Dict[str, Any]]) -> List[str]:
    prompts: List[str] = []
    for entry in data:
        messages = [
            {
                "role": "user",
                "content": USER_TEMPLATE.format(
                    video_title=entry.get("Video Title", "N/A"),
                    video_url=entry.get("Video URL", "N/A"),
                    publish_date=entry.get("Publish Date", "N/A"),
                    video_category=entry.get("Video Category", "N/A"),
                    comment=entry.get("Comment", ""),
                ),
            }
        ]
        prompts.append(format_chat_template(tokenizer, messages))
    return prompts


def _try_parse_dict(text: str) -> Optional[dict]:
    text = re.sub(r"^```(?:json)?\s*", "", text.strip())
    text = re.sub(r"\s*```$", "", text.strip())

    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    try:
        obj = ast.literal_eval(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    return None


def parse_model_output(response: str) -> dict:
    result = {
        "Hateful/Not Hateful": None,
        "Target Group": None,
        "Hate Category": None,
        "Explanation": None,
    }

    if not response or not response.strip():
        return result

    cleaned_text = response.strip()
    parsed_dict = _try_parse_dict(cleaned_text)
    if parsed_dict:
        for key in result:
            val = parsed_dict.get(key)
            if val is not None and str(val).strip() and str(val).strip().upper() != "N/A":
                result[key] = str(val).strip()
        return result

    field_pattern = re.compile(
        r"(?im)^[\-\*\#]?\s*(Hateful/Not Hateful|Target Group|Hate Category|Explanation)\s*:\s*(.+)$"
    )
    for match in field_pattern.finditer(cleaned_text):
        key = match.group(1).strip()
        value = match.group(2).strip()
        result[key] = value
    if result["Explanation"] is None:
        result["Explanation"] = cleaned_text
    return result


def vllm_infer(
    model_name_or_path: str,
    adapter_name_or_path: Optional[str] = None,
    dataset_path: str = "organized/llamafactory_data/test.json",
    max_samples: Optional[int] = None,
    save_name: str = "hate_predictions.jsonl",
    temperature: float = 0.95,
    top_p: float = 0.7,
    top_k: int = 50,
    max_new_tokens: int = 1024,
    repetition_penalty: float = 1.0,
    skip_special_tokens: bool = True,
    seed: Optional[int] = None,
    pipeline_parallel_size: int = 1,
    batch_size: int = 32,
    max_model_len: int = 4096,
    dtype: str = "auto",
    trust_remote_code: bool = True,
):
    if not VLLM_AVAILABLE:
        raise ImportError("vLLM is not available. Please install it with: pip install vllm")

    device_count = get_device_count()
    if pipeline_parallel_size > device_count:
        raise ValueError(
            f"Pipeline parallel size ({pipeline_parallel_size}) should be <= number of GPUs ({device_count})."
        )

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    data = load_json_dataset(dataset_path, max_samples=max_samples)
    prompts = make_prompt(tokenizer, data)
    if not prompts:
        raise ValueError("No valid prompts found in dataset")

    llm = LLM(
        model=model_name_or_path,
        trust_remote_code=trust_remote_code,
        dtype=dtype,
        max_model_len=max_model_len,
        tensor_parallel_size=max(device_count // pipeline_parallel_size, 1),
        pipeline_parallel_size=pipeline_parallel_size,
        disable_log_stats=True,
        enable_lora=adapter_name_or_path is not None,
    )

    sampling_params = SamplingParams(
        repetition_penalty=repetition_penalty,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k if top_k > 0 else -1,
        max_tokens=max_new_tokens,
        skip_special_tokens=skip_special_tokens,
        seed=seed,
    )

    lora_request = None
    if adapter_name_or_path:
        lora_request = LoRARequest("default", 1, adapter_name_or_path)

    results_out: List[Dict[str, Any]] = []
    for start in tqdm(range(0, len(prompts), batch_size), desc="Processing batches"):
        batch_prompts = prompts[start : start + batch_size]
        batch_data = data[start : start + batch_size]
        results = llm.generate(batch_prompts, sampling_params, lora_request=lora_request)

        for item, result in zip(batch_data, results):
            generated_text = result.outputs[0].text.strip()
            item = dict(item)
            item["response"] = generated_text
            item["prediction"] = parse_model_output(generated_text)
            results_out.append(item)

    gc.collect()

    out_path = Path("/tmp") / save_name
    with out_path.open("w", encoding="utf-8") as f:
        for item in results_out:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Saved predictions to {out_path}")


if __name__ == "__main__":
    fire.Fire(vllm_infer)
