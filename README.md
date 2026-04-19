# BANHADEX

**BANHADEX: Towards Explainable HAte Speech Detection in Bangla using Human Annotated EXplanation**

Authors: Faisal Hossain Raqib, Akm Moshirur Rahman, Md Fahim, Md Tahmid Hasan Fuad, Md Farhan Ishmam, Faria Sultana, M Ashraful Amin, Amin Ahsan Ali, AKM Mahbubur Rahman

[![ACL Anthology](https://img.shields.io/badge/ACL%20Anthology-2026-1f77b4?style=flat-square)](https://aclanthology.org/)
[![ACL Main 2026](https://img.shields.io/badge/ACL%20Main-2026-111111?style=flat-square)](https://2026.aclweb.org/)
[![Code](https://img.shields.io/badge/Code-GitHub-2b6cb0?style=flat-square)](https://github.com/)
[![Dataset](https://img.shields.io/badge/Dataset-Hugging%20Face-ff7f0e?style=flat-square)](https://huggingface.co/datasets/pltops/BANHADEX)

Hugging Face dataset repo: <https://huggingface.co/datasets/pltops/BANHADEX>

Fine-tuned model repos:

- [phi4-14B-banhadex](https://huggingface.co/pltops/phi4-14B-banhadex)
- [llama3.1-8b-banhadex](https://huggingface.co/pltops/llama3.1-8b-banhadex)
- [qwen-2.5-banhadex](https://huggingface.co/pltops/qwen-2.5-banhadex)
- [gemma3-12B-banhadex](https://huggingface.co/pltops/gemma3-12B-banhadex)
- [mistral-7B-banhadex](https://huggingface.co/pltops/mistral-7B-banhadex)

This bundle contains the dataset-side files needed to:

1. Prepare BANHADEX for fine-tuning in LLaMA-Factory
2. Run inference on a fine-tuned model with vLLM
3. Evaluate the model on the held-out test split

## Dataset layout

The source data is organized into two labels:

- `Hate`
- `Non Hate`

Each label has its own train/test split. The local conversion script merges them into a single supervised chat dataset while preserving the original split boundaries:

- `organized/llamafactory_data/train.json`
- `organized/llamafactory_data/test.json`

Each row is converted to the ShareGPT format expected by LLaMA-Factory:

- `system`: shared task instruction
- `conversations[0]`: user prompt with video metadata and comment
- `conversations[1]`: assistant answer with explanation and label fields

## Files in this bundle

- `prepare_llamafactory_hate_dataset.py`: converts the source CSV files into LLaMA-Factory JSON
- `dataset_info.json`: LLaMA-Factory dataset registry entry for BANHADEX
- `llamafactory_data/train.json`: merged training split
- `llamafactory_data/test.json`: merged test split
- `vllm_infer_hate.py`: vLLM inference script for the BANHADEX prompt schema

## Fine-tuning with LLaMA-Factory

Use the generated JSON files as a custom ShareGPT dataset.

Typical flow:

1. Copy `organized/llamafactory_data/train.json` and `organized/llamafactory_data/test.json` into the `data/` directory of LLaMA-Factory, or point `dataset_info.json` to this path.
2. Add the BANHADEX entry from `organized/dataset_info.json` into `LLaMA-Factory/data/dataset_info.json`.
3. Select the dataset name in your training config.
4. Run supervised fine-tuning with your chosen base model.

Example training config fields:

```yaml
stage: sft
do_train: true
dataset: hate_train
template: llama3
cutoff_len: 2048
```

Recommended starting point:

- use `train.json` for training
- keep `test.json` untouched for evaluation

## Testing a finetuned model

After training, evaluate the finetuned model on `organized/llamafactory_data/test.json`.

The inference script builds prompts from:

- video title
- video URL
- publish date
- video category
- comment text

It then asks the model to return:

- `Hateful/Not Hateful`
- `Target Group`
- `Hate Category`
- `Explanation`

### vLLM inference

Run the local script against the test split:

```bash
python organized/vllm_infer_hate.py \
  --model_name_or_path /path/to/base-or-merged-model \
  --adapter_name_or_path /path/to/lora-adapter \
  --dataset_path organized/llamafactory_data/test.json \
  --save_name banhadex_predictions.jsonl
```

If you merged the LoRA adapter into the base model, omit `--adapter_name_or_path`.

## Notes

- The dataset includes human-written explanations, so the model can be trained to produce both a label and a rationale.
- The test split is kept separate so that finetuning and evaluation stay comparable.
- The local helper files are meant to be copied into the LLaMA-Factory project if you want a repo-native training setup.
