"""Evidence filter after finish(): from rank 4 on, a heading without any evidence is dropped. Done in code only, the
model does not see it and is not asked anything (logic from prototypes/ie-agent-november).

The rank is the position in the list of finish() (without unknown and repeated IDs). Ranks 1 to 3 are always kept.
Evidence for a later heading is one of three signals, all from the title and the training data, never from the gold
of the document itself:

1. its GND name or the model's candidate word occurs in the title
2. one of the 5 title examples has this heading
3. in the training gold it is among the 20 most frequent partners of another heading of the list (or the other way)

The abstract and the table of contents are no evidence, on purpose: the model takes its candidates from them.
"""
import re
import unicodedata

FROM_RANK = 4  # fixed, not tuned
MIN_STEM = 5  # names shorter than this must match as a whole word ("Rom" must not match "Romantik")


def _norm(text):
    return unicodedata.normalize("NFC", str(text)).lower()


def occurs_in_title(name, title):
    """Lowercase, without the qualifier and the part after an inversion comma ("Madariaga, Salvador de" ->
    "madariaga"). Longer names match by stem, so "Biografie" also matches "Biografien"."""
    name = _norm(name).split(" (")[0].split(" <")[0].split(", ")[0].strip()
    title = _norm(title)
    if len(name) < 3:
        return False
    if len(name) < MIN_STEM:
        return re.search(rf"\b{re.escape(name)}\b", title) is not None
    return name[: max(MIN_STEM, len(name) - 2)] in title


def has_evidence(gnd_id, names, title, examples, others, cooccurrence):
    """names: GND name, candidate word, ...; examples: [[text, labels, "id, id"], ...]; others: the whole list."""
    if any(occurs_in_title(n, title) for n in names):
        return True
    if any(gnd_id in {x.strip() for x in str(ids).split(",")} for _, _, ids in examples):
        return True
    partners = cooccurrence.get(gnd_id, ())
    return any(o != gnd_id and (o in partners or gnd_id in cooccurrence.get(o, ())) for o in others)


def filter_by_evidence(ids, evidence):
    """Keeps ranks 1 to FROM_RANK - 1, later ranks only if evidence(gnd_id) is true. Returns (kept, dropped)."""
    kept, dropped = [], []
    for rank, gnd_id in enumerate(ids, 1):
        (kept if rank < FROM_RANK or evidence(gnd_id) else dropped).append(gnd_id)
    return kept, dropped
