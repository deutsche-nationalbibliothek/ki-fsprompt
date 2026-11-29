"""Data loading: documents, gold and few-shot examples (from ie-agent preprocess), and mapping onto the GND with
mapping.py of KI-FS Prompt (src/mapping/). The GND graph is in gnd/."""
import threading
import unicodedata

import numpy as np
import pandas as pd
import pyarrow.ipc
import requests
import weaviate
from weaviate.classes.query import Filter

from mapping.mapping import Mapping

from .config import examples_csv, path, section_csv

# The sections with few-shot examples (the enum of get_examples) and their folder in preprocessed/.
EXAMPLE_SOURCES = {
    "title": "title",
    "abstract_intro": "abstract_intro",
    "toc": "toc_strict",
}


# ---------------------------------------------------------------------------------------------------------
# Gold: the headings the indexers assigned
# ---------------------------------------------------------------------------------------------------------

def title_gold(cfg):
    """The ground truth of kind title: idn and uri of the assigned headings."""
    gt = pyarrow.ipc.open_file(path(cfg, "ground_truth")).read_all().to_pandas().astype(str)
    return gt[gt["kind"] == "title"]


def load_gold(cfg):
    """doc_id -> set of GND IDs assigned to it."""
    gt = title_gold(cfg)
    gold = {}
    for doc, uri in zip(gt["idn"], gt["uri"]):
        # https://d-nb.info/gnd/040436802 -> 040436802
        gold.setdefault(doc, set()).add(uri.split("/")[-1])
    return gold


# ---------------------------------------------------------------------------------------------------------
# Documents: title, sections, few-shot examples (loaded once for all documents)
# ---------------------------------------------------------------------------------------------------------

class Documents:
    def __init__(self, cfg):
        split = cfg["run"]["split"]

        # 1. Titles (preprocess.py).
        titles = pd.read_csv(section_csv(cfg, "title", split), dtype=str)
        self.title = dict(zip(titles["doc_id"], titles["text"]))

        # 2. Abstract or introduction (what read_abstract_intro returns).
        ai = pd.read_csv(section_csv(cfg, "abstract_intro", split), dtype=str)
        self.ids = ai["doc_id"].tolist()  # the documents with an abstract or introduction (827 of validate)
        self.abstract_intro = dict(zip(ai["doc_id"], ai["text"]))

        # Was it an abstract or the introduction? Shown to the model, therefore German.
        source = pd.read_csv(section_csv(cfg, "abstract_intro", split).with_name(f"{split}_sources.csv"), dtype=str)
        is_abstract = source["source"].str.startswith("Abstract")
        self.source = dict(zip(source["doc_id"], is_abstract.map({True: "Abstract", False: "Einleitung"})))

        # 3. Table of contents (empty text: the document has none).
        toc = pd.read_csv(section_csv(cfg, "toc_strict", split), dtype=str).fillna({"text": ""})
        self.toc = dict(zip(toc["doc_id"], toc["text"]))

        # 4. Few-shot examples per section: doc_id -> [[text, heading names, heading IDs], ...].
        self.examples = {}
        for section, folder in EXAMPLE_SOURCES.items():
            retrieved = pd.read_csv(
                examples_csv(cfg, folder, split),
                dtype=str,
                usecols=["doc_id", "prompt_text", "prompt_label_texts", "prompt_labels"],
            )
            self.examples[section] = {
                doc: group[["prompt_text", "prompt_label_texts", "prompt_labels"]].values.tolist()
                for doc, group in retrieved.groupby("doc_id")
            }


# ---------------------------------------------------------------------------------------------------------
# Mapping onto the GND: map() with mapping.py of KI-FS Prompt, closest() for the narrower terms of gnd_context
# ---------------------------------------------------------------------------------------------------------

class Mapper:
    def __init__(self, cfg):
        self.cfg = cfg["mapping"]
        self._local = threading.local()  # one Weaviate connection per thread

    def _weaviate(self):
        if getattr(self._local, "client", None) is None:
            self._local.client = weaviate.connect_to_local(port=self.cfg["weaviate_port"])
        return self._local.client

    def _embed(self, text):
        """The embedding of a text, from Text Embeddings Inference (TEI)."""
        response = requests.post(
            f"http://127.0.0.1:{self.cfg['tei_port']}/embed",
            json={"inputs": text},
            timeout=60,
        )
        return np.array(response.json()).reshape(-1)

    def _collection(self):
        return self._weaviate().collections.get(self.cfg["collection"])

    def closest(self, text, gnd_ids, limit):
        """Up to limit of the gnd_ids closest in meaning to text, using the vectors stored in Weaviate."""
        hits = self._collection().query.near_vector(
            near_vector=list(self._embed(unicodedata.normalize("NFC", text))),
            target_vector="label_vector",
            limit=limit * 5,  # one ID can have several entries in the collection
            filters=Filter.by_property("label_id").contains_any(list(gnd_ids)),
        ).objects
        ids = [hit.properties["label_id"] for hit in hits]
        return list(dict.fromkeys(ids))[:limit]

    def map(self, candidate):
        """The closest GND heading to a free candidate: Mapping.query_vector_database of mapping.py (hybrid search,
        words + vector). score is the hybrid score (shown to the model), cosine_similarity decides whether the hit is
        accepted."""
        if getattr(self._local, "mapping", None) is None:
            hyperparameters = {"search": self.cfg["search"], "alpha": self.cfg["alpha"], "host": self.cfg["tei_port"]}
            self._local.mapping = Mapping(hyperparameters, self.cfg["collection"], None, False, self._weaviate())
        hit = self._local.mapping.query_vector_database(candidate)[candidate]
        return {
            "candidate": candidate,
            "gnd_id": hit["label_id"],
            "term": hit["term"],
            "score": round(float(hit["hybrid_score"]), 3),
            "cosine_similarity": float(hit["cosine_similarity"]),
        }
