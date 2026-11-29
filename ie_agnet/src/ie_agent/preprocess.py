"""ie-agent preprocess: runs the copied KI-FS Prompt scripts in src/preprocessing/ with the arguments from config.yaml,
as pipelines/preprocess/dvc.yaml and pipelines/train/dvc.yaml do in KI-FS Prompt, and builds the GND graph.

Prepared are the training documents (they are the examples) and run.split (the documents the agent annotates):

    vocab        Weaviate collection of all GND names (mapping.collection), for map_to_gnd
    titles       preprocessed/prefLabels.csv and preprocessed/title/<split>.csv
    sections     preprocessed/<section>/<split>.csv (+ .arrow, abstract_intro also _sources.csv)
    collections  one Weaviate collection of the training documents per section
    examples     preprocessed/examples/<section>/<split>.csv: the closest training documents of every document
    gnd          the GND graph for gnd_context (gnd.folder)

The split gr (graded relevance sample, no gold) has its own raw data: the titles come from the full-text JSONs
(write_titles of prepare_gr.py), the sections from paths.gr_sections_raw.
"""
import json
import subprocess
import sys
from pathlib import Path

from preprocessing.prepare_gr import write_titles

from .config import PROJECT, examples_csv, path, section_csv
from .gnd import build_gnd

STEPS = ["vocab", "titles", "sections", "collections", "examples", "gnd"]


def run_script(cfg, script, *flags, **args):
    """python src/preprocessing/<script> --key value ..., run in the output folder (the scripts write logs/ there)."""
    command = [sys.executable, str(PROJECT / "src/preprocessing" / script), *flags]
    for key, value in args.items():
        command += [f"--{key}", *map(str, value if isinstance(value, list) else [value])]
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=cfg["preprocessing"]["folder"], check=True)


def raw_data(cfg, split):
    """The raw data of a split: titles (TSV and Arrow index), the folder of the Docling sections and whether it has
    subfolders (as pipelines/preprocess/params.yaml: the gr files are not sharded, preprocess_selektion.py --flat)."""
    if split == "gr":
        gr = Path(cfg["preprocessing"]["folder"]) / "gr"
        return gr / "titles.tsv.gz", gr / "index.arrow", path(cfg, "gr_sections_raw"), ["--flat"]
    titles = path(cfg, "titles")
    return titles / f"{split}.tsv.gz", titles / f"{split}.arrow", path(cfg, "sections_raw"), []


def preprocess(cfg, steps):
    p, mapping = cfg["preprocessing"], cfg["mapping"]
    out = Path(p["folder"])
    out.mkdir(parents=True, exist_ok=True)
    split = cfg["run"]["split"]
    splits = list(dict.fromkeys(["train", split]))
    pref_labels = out / "prefLabels.csv"

    if "vocab" in steps:
        run_script(
            cfg, "create_vocab_collection.py",
            ttl_file=path(cfg, "gnd_ttl"),
            collection_name=mapping["collection"],
            model_name=cfg["embedding"]["model"],
            overwrite="true",
            TEI_port=mapping["tei_port"],
            use_altLabels=str(mapping["use_altLabels"]).lower(),
            manifest_out=out / "vocab_manifest.json",
        )

    if "titles" in steps:
        run_script(cfg, "extract_prefLabels.py", ttl_file=path(cfg, "gnd_ttl"), csv_output=pref_labels)
        for s in splits:
            tsv, index, _, _ = raw_data(cfg, s)
            if s == "gr":
                # Only the titles: the full texts prepare_gr.py also writes are not read by the agent.
                write_titles(path(cfg, "gr_title_arrow"), path(cfg, "gr_fulltext"), tsv, index)
            run_script(
                cfg, "preprocess.py",
                tsv_gz_file=tsv,
                index_file=index,
                gnd_pref_labels=pref_labels,
                csv_output=section_csv(cfg, "title", s),
            )

    if "sections" in steps:
        for section, settings in p["sections"].items():
            for s in splits:
                _, index, sections_raw, flat = raw_data(cfg, s)
                csv = section_csv(cfg, section, s)
                # With a fallback (abstract, else introduction) the sources file says which part each text came from.
                with_fallback = len(settings["part_dir"]) > 1
                sources = {"source_output": csv.with_name(f"{s}_sources.csv")} if with_fallback else {}
                run_script(
                    cfg, "preprocess_selektion.py", *flat,
                    part_dir=[sections_raw / d for d in settings["part_dir"]],
                    part_suffix=settings["part_suffix"],
                    cleaning=settings["cleaning"],
                    empty_policy=settings["empty_policy"],
                    index_file=index,
                    ground_truth=path(cfg, "ground_truth"),
                    csv_output=csv,
                    index_output=csv.with_suffix(".arrow"),
                    **sources,
                )

    if "collections" in steps:
        for section, collection in p["collections"].items():
            run_script(
                cfg, "create_train_collection.py", "--overwrite",
                text_data=section_csv(cfg, section, "train"),
                collection_name=collection,
                text_type=p["text_type"],
                chunk_size=p["chunk_size"],
                batch_size=p["batch_size"],
                embedding_model=cfg["embedding"]["model"],
                manifest_out=out / "collections" / f"{section}_manifest.json",
            )

    if "examples" in steps:
        for section, collection in p["collections"].items():
            output = examples_csv(cfg, section, split)
            output.parent.mkdir(parents=True, exist_ok=True)  # retrieve.py does not create it
            run_script(
                cfg, "retrieve.py",
                input_text_data=section_csv(cfg, section, split),
                output_file=output,
                n_examples=p["n_examples"],
                host=mapping["tei_port"],
                collection_name=collection,
            )

    if "gnd" in steps:
        print(json.dumps(build_gnd(cfg), ensure_ascii=False, indent=2))
