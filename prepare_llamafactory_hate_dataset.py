#!/usr/bin/env python3
"""
Convert the hate dataset into LLaMA-Factory sharegpt JSON files.

Output:
  organized/llamafactory_data/train.json
  organized/llamafactory_data/test.json

The files preserve the original training/test split structure:
  - Hate/split/train + Non Hate/split/train -> train.json
  - Hate/split/test + Non Hate/split/test -> test.json
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Any


BASE_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = BASE_DIR / "organized" / "llamafactory_data"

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
"{comment}" """


def _read_csv_rows(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cleaned: Dict[str, Any] = {}
            for key, value in row.items():
                key = key.lstrip("\ufeff")
                if value is None or value == "":
                    cleaned[key] = None
                else:
                    cleaned[key] = value
            if cleaned.get("sample") is not None:
                cleaned["sample"] = int(cleaned["sample"])
            rows.append(cleaned)
    rows.sort(key=lambda item: item["sample"])
    return rows


def _render_assistant(row: Dict[str, Any]) -> str:
    hateful = str(row.get("H/NH", "")).strip().upper() == "H"
    hn = "Hateful" if hateful else "Not Hateful"
    target_group = row.get("Target Group") or "N/A"
    hate_category = row.get("Hate Category") or "N/A"
    explanation = row.get("explanation") or ""

    parts = [explanation.strip(), "", f"Hateful/Not Hateful: {hn}"]
    parts.append(f"Target Group: {target_group}")
    parts.append(f"Hate Category: {hate_category}")
    return "\n".join(parts).strip()


def _to_sharegpt(row: Dict[str, Any]) -> Dict[str, Any]:
    user_text = USER_TEMPLATE.format(
        video_title=row.get("Video Title", "N/A"),
        video_url=row.get("Video URL", "N/A"),
        publish_date=row.get("Publish Date", "N/A"),
        video_category=row.get("Video Category", "N/A"),
        comment=row.get("Comment", ""),
    ).strip()

    return {
        "conversations": [
            {"from": "human", "value": user_text},
            {"from": "gpt", "value": _render_assistant(row)},
        ],
        "system": SYSTEM_PROMPT,
    }


def build_split(split_name: str) -> List[Dict[str, Any]]:
    split_rows = []
    split_rows.extend(_read_csv_rows(BASE_DIR / "Hate" / "split" / split_name / f"{split_name}.csv"))
    split_rows.extend(_read_csv_rows(BASE_DIR / "Non Hate" / "split" / split_name / f"{split_name}.csv"))
    split_rows.sort(key=lambda item: item["sample"])
    return [_to_sharegpt(row) for row in split_rows]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_data = build_split("train")
    test_data = build_split("test")

    (OUT_DIR / "train.json").write_text(json.dumps(train_data, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "test.json").write_text(json.dumps(test_data, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote {len(train_data)} train rows to {OUT_DIR / 'train.json'}")
    print(f"Wrote {len(test_data)} test rows to {OUT_DIR / 'test.json'}")


if __name__ == "__main__":
    main()
