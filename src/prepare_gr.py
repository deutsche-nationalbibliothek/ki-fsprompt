from argparse import ArgumentParser
import json
import logging
from pathlib import Path
import re

import pandas as pd
import pyarrow
import pyarrow.ipc


LOGGER = logging.getLogger(__name__)


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(
        description="Prepare the graded relevance sample: titles as TSV with an Arrow index (like corpora/title/) "
        "and the full-text JSONs as <idn>.md (only the full text)."
    )
    parser.add_argument("--title_arrow", required=True, help="sci-ger-ftoa-title.arrow: idn and kind of each document")
    parser.add_argument("--fulltext_dir", required=True, help="sci-ger-ftoa-ft30k: <idn>-ft.json")
    parser.add_argument("--title_output", required=True, help="Output TSV (gzip) with one title per line")
    parser.add_argument("--index_output", required=True, help="Output Arrow index with columns idn, kind, location")
    parser.add_argument("--fulltext_output", required=True, help="Output folder for <idn>.md, e.g. corpora/GR_Fulltext_30k")
    return parser


def clean_title(title: str) -> str:
    """metadata.title of the JSON, cleaned like the titles of corpora/title/.

    sci-ger-ftoa-title.tsv.gz has the same titles, but without the "." between title and subtitle, so the JSON
    is used. "@" marks the first word after an article for sorting ("Die @Diskussion") and is removed. When the
    title itself ends with ".", the separator makes "..", which becomes "." ("..." stays)."""
    title = title.replace("@", "")
    return re.sub(r"(?<!\.)\.\.(?!\.)", ".", title)


def write_titles(title_arrow: Path, fulltext_dir: Path, title_output: Path, index_output: Path) -> int:
    """Titles as TSV (text, empty labels) and the index with location = line in the TSV, like corpora/title/."""
    index = pyarrow.ipc.open_file(title_arrow).read_all().to_pandas().astype(str)

    titles = []
    for idn in index["idn"]:
        path = fulltext_dir / f"{idn}-ft.json"
        if not path.exists():
            raise FileNotFoundError(f"No full-text JSON, so no title for {idn}: {path}")
        record = json.loads(path.read_text(encoding="utf-8"))
        titles.append(clean_title(record["metadata"]["title"]))
    index["location"] = [str(line) for line in range(len(index))]

    title_output.parent.mkdir(parents=True, exist_ok=True)
    tsv = pd.DataFrame({"text": titles, "labels": ""})
    tsv.to_csv(title_output, sep="\t", header=False, index=False, compression="gzip")

    index_output.parent.mkdir(parents=True, exist_ok=True)
    table = pyarrow.Table.from_pandas(index[["idn", "kind", "location"]], preserve_index=False)
    with pyarrow.ipc.new_file(index_output, table.schema) as writer:
        writer.write_table(table)
    return len(index)


def write_fulltexts(fulltext_dir: Path, out_dir: Path) -> int:
    """<idn>-ft.json -> <idn>.md with only the full text.

    The field text starts with the catalogue title and a literal "\\n\\n" (backslash, n) before the full text.
    That header is not in the PDFBox full texts of the other splits, so it is removed."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n_files = 0
    for path in sorted(fulltext_dir.glob("*-ft.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        idn = str(record["document_id"])
        header = record["metadata"]["title"] + "\\n\\n"
        if not record["text"].startswith(header):
            raise ValueError(f"{path.name}: text does not start with the title and \\n\\n")
        target = out_dir / f"{idn}.md"
        target.write_text(record["text"][len(header):], encoding="utf-8")
        n_files += 1
    return n_files


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    fulltext_dir = Path(args.fulltext_dir)

    n_titles = write_titles(Path(args.title_arrow), fulltext_dir, Path(args.title_output), Path(args.index_output))
    LOGGER.info("Wrote %s titles to %s and index to %s", n_titles, args.title_output, args.index_output)

    n_fulltexts = write_fulltexts(fulltext_dir, Path(args.fulltext_output))
    LOGGER.info("Wrote %s full texts to %s", n_fulltexts, args.fulltext_output)


if __name__ == "__main__":
    main()
