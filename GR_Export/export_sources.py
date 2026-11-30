"""
File name: export_sources.py
Description: Joins the headings of KI_FSPrompt (condition C, DNB baseline) and the ie-agent into one row
 per (doc_id, label_id), with which system proposed it, its rank, score and free keywords.
 Output: QM_Paket_Harb_sources.csv
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KI_FSPROMPT = ROOT / "pipelines/train/results"
AGENT = ROOT / "ie_agnet/results/Qwen3.8-27B-FP8"
PREF_LABELS = ROOT / "ie_agnet/preprocessed/prefLabels.csv"


def ki_fsprompt(run_dir: Path, top: int) -> pd.DataFrame:
    """The first `top` headings of a KI_FSPrompt run, ordered by the score of the rank stage."""
    mapped = pd.read_csv(run_dir / "mapped_predictions.csv", dtype={"doc_id": str, "label_id": str})
    mapped = mapped.sort_values("cosine_similarity", ascending=False)
    best = mapped.drop_duplicates(["doc_id", "label_id"])[["doc_id", "label_id", "term", "cosine_similarity"]]
    keywords = (
        mapped.dropna(subset=["candidate"])
        .drop_duplicates(["doc_id", "label_id", "candidate"])
        .groupby(["doc_id", "label_id"])["candidate"]
        .agg(" | ".join)
        .rename("free_keywords")
    )
    ranked = pd.read_csv(run_dir / "rank/ranked_predictions.csv", dtype={"doc_id": str, "label_id": str})

    df = best.join(keywords, on=["doc_id", "label_id"])
    df = df.merge(ranked[["doc_id", "label_id", "score"]], on=["doc_id", "label_id"])
    df = df.sort_values(["doc_id", "score", "cosine_similarity"], ascending=[True, False, False])
    df["rank"] = df.groupby("doc_id").cumcount() + 1
    df = df[df["rank"] <= top].rename(columns={"term": "gnd_term"})
    return df[["doc_id", "label_id", "gnd_term", "free_keywords", "rank", "score"]]


def agent(run_dir: Path, labels: dict) -> pd.DataFrame:
    """All headings the ie-agent assigned, in the order of finish()."""
    log = {}
    for line in open(run_dir / "log.jsonl", encoding="utf-8"):
        entry = json.loads(line)
        log[entry["doc_id"]] = entry

    rows = []
    for doc_id, entry in log.items():
        if "error" in entry:
            continue
        keywords, variants, context = {}, set(), set()
        for step in entry["steps"]:
            if step["tool"] == "gnd_context":
                context.update(step.get("shown", []))
            if step["tool"] == "map_to_gnd":
                variants.update(step.get("variants", []))
                for result in step.get("results", []):
                    if result["gnd_id"]:
                        keywords.setdefault(result["gnd_id"], []).append(result["candidate"])

        for label_id in dict.fromkeys(entry["gnd_ids"]):
            if label_id in keywords:
                source = "map_to_gnd"
            elif label_id in variants:
                source = "variant"
            elif label_id in context:
                source = "gnd_context"
            else:
                source = "unknown"
            words = list(dict.fromkeys(keywords.get(label_id, [])))
            rows.append({
                "doc_id": doc_id,
                "label_id": label_id,
                "gnd_term": labels.get(label_id),
                "free_keywords": " | ".join(words) or None,
                "source": source,
            })
    return pd.DataFrame(rows)


def join(systems: dict) -> pd.DataFrame:
    """One row per (doc_id, label_id) over all systems. Nothing is cut."""
    keys = ["doc_id", "label_id"]
    wide = pd.concat([df[keys] for df in systems.values()]).drop_duplicates()
    for name, df in systems.items():
        part = df.set_index(keys).drop(columns="gnd_term").add_prefix(f"{name}_")
        wide = wide.join(part.assign(**{f"in_{name}": True}), on=keys)
        wide[f"in_{name}"] = wide[f"in_{name}"].fillna(False).astype(bool)

    # Free keywords and GND term of all systems, the agent first.
    def free_keyword(row):
        words = [w for name in systems for w in str(row[f"{name}_free_keywords"]).split(" | ")
                 if pd.notna(row[f"{name}_free_keywords"])]
        return " | ".join(dict.fromkeys(words)) or None

    wide["free_keyword"] = wide.apply(free_keyword, axis=1)
    terms = pd.concat([df[keys + ["gnd_term"]] for df in systems.values()]).dropna().drop_duplicates(keys)
    wide = wide.merge(terms, on=keys, how="left")

    flags = [f"in_{name}" for name in systems]
    rest = [c for c in wide.columns if c not in keys + flags]
    return wide[keys + flags + rest].sort_values(keys).reset_index(drop=True)


def execute():
    parser = ArgumentParser()
    parser.add_argument("--ki_fsprompt_c", default=KI_FSPROMPT / "title_abstract_intro_gr/qwen-3p8-27B", type=Path)
    parser.add_argument("--ki_fsprompt_dnb", default=KI_FSPROMPT / "dnb_baseline_gr/qwen-3p8-27B", type=Path)
    parser.add_argument(
        "--agent",
        default=AGENT / "reasoning-on_gnd_context-on_toc-on_examples-optional_no-evidence-filter_split-gr",
        type=Path,
    )
    parser.add_argument("--top_ki_fsprompt", default=8, type=int)
    parser.add_argument("--output_file", default=Path(__file__).parent / "QM_Paket_Harb_sources.csv", type=Path)
    args = parser.parse_args()

    labels = pd.read_csv(PREF_LABELS, dtype=str).set_index("label_id")["label_text"].str.normalize("NFC").to_dict()
    systems = {
        "agent": agent(args.agent, labels),
        "KI_FSPrompt_c": ki_fsprompt(args.ki_fsprompt_c, args.top_ki_fsprompt),
        "KI_FSPrompt_dnb": ki_fsprompt(args.ki_fsprompt_dnb, args.top_ki_fsprompt),
    }
    # Only documents with suggestions from every system, so the systems are compared on the same documents.
    common = set.intersection(*(set(df["doc_id"]) for df in systems.values()))
    systems = {name: df[df["doc_id"].isin(common)] for name, df in systems.items()}
    wide = join(systems)
    wide.to_csv(args.output_file, index=False)
    print(f"{len(wide)} rows, {wide['doc_id'].nunique()} documents -> {args.output_file}")


if __name__ == "__main__":
    execute()
