# Validation status

This release is prepared under an explicit static-only constraint. The following checks are supplied and used during source preparation without importing project modules:

- Parse Python source with the standard-library AST parser.
- Resolve repository-local import targets.
- Read JSON configs and GPU profile command targets.
- Inspect training/validation data settings and model/data class consistency.
- Check local documentation links and English source/documentation text.
- Check offline viewer JavaScript syntax with Node's parser, without executing the viewer.
- Compare packaged source bytes against the working source.

No model forward/backward pass, optimizer step, demo generation, inference, CUDA probe, GPU benchmark, dataset evaluation or target runtime check was executed locally. Runtime correctness, memory use, convergence and paper-result reproduction remain unverified. Do not treat static success as GPU training success.

Run `python tools/check_source.py` for the dependency-free static checks. `tools/check_runtime.py` is provided for the target machine and explicitly executes numerical model checks when requested. `python gpu.py doctor --probe` also executes a tiny CUDA diagnostic when requested; it is not part of the static checks.

The offline demo's initial scene is an illustration, not an inference artifact. Actual model predictions appear only after you run the demo script or load a prediction. No paper metrics are presented as results from this source package.
