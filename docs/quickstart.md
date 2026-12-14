# Quick Start

1. Create the conda environment and install the package:

   ```bash
   conda env create -f environment.yml
   conda activate hirs-agent
   pip install -e .
   ```

2. Use an existing OpenAI-compatible endpoint or start a local one. With vLLM installed, this example serves a local model as `my-model`.

   ```bash
   vllm serve /path/to/models/my-model --served-model-name my-model
   ```

3. Set `endpoint.base_url` and `endpoint.model` in `configs/runtime.yaml`. For the example above, use `http://127.0.0.1:8000/v1` and `my-model`.

4. Validate the configuration and run a query.

   ```bash
   python main.py validate
   python main.py run --data-root /path/to/data --question "List the raster files in the data directory."
   ```

The command writes a JSON trace to `runtime/traces/`. Tool products go to `runtime/outputs/`.

To serve a model with a LoRA adapter, follow the example in [models.md](models.md).
