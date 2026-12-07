# Dependencies and attribution

The code uses PyTorch, NumPy, Pillow and tifffile as declared in `requirements.txt`. Their licenses apply independently. General CUDA wheel and optional compiled extension guidance is not a claim that a binary combination was installed or tested for this package.

The optional `backend="cuda"` calls the Mamba-1 `selective_scan_fn` API from [state-spaces/mamba](https://github.com/state-spaces/mamba), distributed upstream under Apache-2.0. No upstream C++/CUDA source or compiled binary is vendored. Install a release that provides `selective_scan_cuda` and is compatible with your Torch, toolkit and driver; follow upstream instructions for build flags. Some current source distributions make the Mamba-1 CUDA extension opt-in.

The portable scan, data conventions, GPU launcher, precision helper and procedural scene utility share code maintained in the owner's earlier repository packages. The ReSMamba architecture and this release's method-specific modules are prepared from the supplied paper. The implementation notes distinguish specified method components from choices needed to complete the source.

The article, optional pretrained checkpoints and datasets are not covered by the code license. No source PDF, benchmark data, third-party model weights, credentials or local runtime environment is included.
