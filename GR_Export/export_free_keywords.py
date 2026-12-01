"""
File name: export_free_keywords.py
Description: Every free keyword of KI_FSPrompt and the ie-agent with the GND heading it was mapped to
 (empty label_id: no heading above the cosine threshold).
 Output: free_keywords.csv (doc_id, label_id, gnd_term, free_keyword, cosine_similarity)
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KI_FSPROMPT = ROOT / "pipelines/train/results"
AGENT = ROOT / "ie_agnet/results/Qwen3.8-27B-FP8"
PREF_LABELS = ROOT / "ie_agnet/preprocessed/prefLabels.csv"
COLUMNS = ["doc_id", "label_id", "gnd_term", "free_keyword", "cosine_similarity"]


def ki_fsprompt(run_dir: Path) -> pd.DataFrame:
    completions = pd.read_csv(run_dir / "completions.csv", dtype=str)[["doc_id", "candidate"]].dropna()
    mapped = pd.read_csv(run_dir / "mapped_predictions.csv", dtype={"doc_id": str, "label_id": str})
    df = completions.merge(mapped, on=["doc_id", "candidate"], how="left")
    return df.rename(columns={"candidate": "free_keyword", "term": "gnd_term"})[COLUMNS]


def agent(run_dir: Path, labels: dict) -> pd.DataFrame:
    rows = []
    for line in open(run_dir / "log.jsonl", encoding="utf-8"):
        doc = json.loads(line)
        for step in doc.get("steps", []):
            for result in step.get("results", []) if step["tool"] == "map_to_gnd" else []:
                rows.append([str(doc["doc_id"]), result["gnd_id"], labels.get(result["gnd_id"]), result["candidate"], result.get("score")])
    return pd.DataFrame(rows, columns=COLUMNS)


def execute():
    parser = ArgumentParser()
    parser.add_argument("--ki_fsprompt_c", default=KI_FSPROMPT / "title_abstract_intro_gr/qwen-3p8-27B", type=Path)
    parser.add_argument("--ki_fsprompt_dnb", default=KI_FSPROMPT / "dnb_baseline_gr/qwen-3p8-27B", type=Path)
    parser.add_argument(
        "--agent",
        default=AGENT / "reasoning-on_gnd_context-on_toc-on_examples-optional_no-evidence-filter_split-gr",
        type=Path,
    )
    parser.add_argument("--output_file", default=Path(__file__).parent / "free_keywords.csv", type=Path)
    args = parser.parse_args()

    labels = pd.read_csv(PREF_LABELS, dtype=str).set_index("label_id")["label_text"].str.normalize("NFC").to_dict()
    df = pd.concat([ki_fsprompt(args.ki_fsprompt_c), ki_fsprompt(args.ki_fsprompt_dnb), agent(args.agent, labels)])
    df = df.sort_values("cosine_similarity", ascending=False).drop_duplicates(["doc_id", "label_id", "free_keyword"])
    df = df.sort_values(["doc_id", "label_id", "free_keyword"])
    df.to_csv(args.output_file, index=False)
    print(f"{len(df)} free keywords -> {args.output_file}")


if __name__ == "__main__":
    execute()
