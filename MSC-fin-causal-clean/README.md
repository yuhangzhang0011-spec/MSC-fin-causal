# MSC financial causal project — upload-ready copy

This folder contains the project source code, project documentation, and lightweight datasets. It is intended for upload to GitHub.

## Intentionally excluded

- `MSC project_fin/models/`: base-model weights and LoRA adapter weights.
- `MSC project_fin/.venv/`: local Python virtual environment.
- `MSC project_fin.zip`: local archive.
- macOS `.DS_Store` files.

The base-model weights alone are about 20 GB, which exceeds GitHub's normal repository limits. Download or store models separately (for example, on Hugging Face), then place them under `MSC project_fin/models/` locally before running inference or training.
