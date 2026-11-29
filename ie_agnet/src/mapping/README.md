# mapping

`mapping.py` is copied unchanged from `src/mapping.py` in KI-FS Prompt.

`map_to_gnd` uses its class `Mapping` (see `Mapper.map` in `src/ie_agent/data.py`). The settings are under
`mapping:` in `config.yaml`, with the same values as in `pipelines/shared_params.yaml`.

The agent imports it as `from mapping.mapping import Mapping`. Because `mapping.py` imports scikit-learn and tqdm,
both are in the dependencies.
