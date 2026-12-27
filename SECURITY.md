# Security

Please report a vulnerability privately through
[GitHub's advisory form](https://github.com/aselimc/jepa.cpp/security/advisories/new), not in a public issue.
Include the version (`jepa-info --version`), the platform and, if you can, a file or request that
reproduces it. Fixes are made on the latest release.

## What is in scope

- **The GGUF loader.** Files are treated as untrusted: a malformed one should be refused with a message,
  never crash or read out of bounds. [Architecture → Robustness](docs/architecture.md#robustness) describes the
  checks, the fuzz target and the known findings in ggml's own parser.
- **`jepa-server`.** Malformed or oversized requests. The server has no authentication and no TLS, so
  put a reverse proxy in front of it before exposing it beyond localhost.
- **The converters.** H-JEPA checkpoints are pickled modules and are read without running their code
  (`scripts/jepa_convert/torch_object.py`). V-JEPA 2.1 checkpoints are loaded with `weights_only=True`, and
  most other families are safetensors. **The LeWorldModel and V-JEPA 2-AC converters use a full `torch.load`,
  which can run code from the file**, so convert only files from a publisher you trust.
