# preprocessing

The preprocessing scripts from `src/` in KI-FS Prompt, copied. `ie-agent preprocess` runs them with the arguments
from `config.yaml`, in place of the DVC stages.

| Script | Step |
|---|---|
| `extract_prefLabels.py`, `preprocess.py` | `titles` |
| `preprocess_selektion.py` | `sections` |
| `data_adapters/` | `titles`, `sections` |
| `create_vocab_collection.py`, `generate_embeddings.py` | `vocab` |
| `create_train_collection.py` | `collections` |
| `retrieve.py` | `examples` |
| `prepare_gr.py` | `titles` with `--split gr` (only `write_titles` is used) |

Only one file is changed: `generate_embeddings.py` reads the model and the batch size from `config.yaml`
(`embedding:`) instead of `../shared_params.yaml`.

The GND graph (step `gnd`) is the agent's own code, `src/ie_agent/gnd/build.py`.

## Usage

```bash
uv sync --extra preprocessing
uv run ie-agent preprocess                                  # all steps
uv run ie-agent preprocess --steps titles sections          # some of them
uv run ie-agent --split gr preprocess --steps titles sections examples
```

`train` is always prepared, together with the split from `run.split` or `--split`. For `gr` the titles come from the
full-text JSONs and the sections from `corpora/Graded_Relevance`.

Weaviate and TEI have to run for `vocab`, `collections` and `examples`; `vocab` and `collections` also need a GPU.
Everything goes to `preprocessed/`, the GND graph to `gnd_graph/`. The Weaviate collections have their own names, so
the collections of KI-FS Prompt are never overwritten.
