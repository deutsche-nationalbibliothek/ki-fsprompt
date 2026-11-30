"""
File name: export_QM-Paket.py
Description: Writes the file for the graded-relevance assessment from QM_Paket_Harb_sources.csv and checks
 the data contract: (doc_id, label_id) unique, at least 95 % of the documents with at most 15 rows.
 Output: QM_Paket_Harb.csv (doc_id, label_id, gnd_term, free_keyword)
"""

from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent


def execute():
    parser = ArgumentParser()
    parser.add_argument("--input_file", default=HERE / "QM_Paket_Harb_sources.csv", type=Path)
    parser.add_argument("--output_file", default=HERE / "QM_Paket_Harb.csv", type=Path)
    parser.add_argument("--max_per_doc", default=15, type=int)
    parser.add_argument("--min_share", default=0.95, type=float)
    args = parser.parse_args()

    wide = pd.read_csv(args.input_file, dtype={"doc_id": str, "label_id": str})
    assert not wide.duplicated(["doc_id", "label_id"]).any(), "duplicate (doc_id, label_id)"
    share = (wide.groupby("doc_id").size() <= args.max_per_doc).mean()
    assert share >= args.min_share, f"only {share:.1%} of the documents have <= {args.max_per_doc} rows"

    wide[["doc_id", "label_id", "gnd_term", "free_keyword"]].to_csv(args.output_file, index=False)
    print(f"{len(wide)} rows, {wide['doc_id'].nunique()} documents, {share:.1%} with <= {args.max_per_doc} rows "
          f"-> {args.output_file}")


if __name__ == "__main__":
    execute()
