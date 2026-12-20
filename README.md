# eduardogoncalves/llama.cpp: CI branch

This fork keeps three kinds of branches:

| Branch | What it is |
| ------ | ---------- |
| `master` | Exact mirror of [ggml-org/llama.cpp `master`](https://github.com/ggml-org/llama.cpp). Only fast-forwarded by the workflow, never committed to directly. |
| `sd-image-video` | The patch: commits for image/video generation via stable-diffusion.cpp, on top of an upstream `master` commit. Develop here. |
| `ci` (default branch) | Only this README and the GitHub Actions workflow. It is the default branch because scheduled workflows run from the default branch, and keeping it apart from `master` lets `master` stay identical to upstream. |

## Workflow: `Sync, patch and release (Windows x64 CUDA 13)`

[`.github/workflows/windows-cuda-release.yml`](.github/workflows/windows-cuda-release.yml) runs daily at 06:00 UTC and on demand (Actions tab, "Run workflow"):

1. **sync-master**: fast-forwards `master` to upstream (`POST /repos/{repo}/merge-upstream`). Needs the `SYNC_TOKEN` secret (below); without it the step only warns.
2. **prepare**: takes the commits of `sd-image-video` that are not in upstream and rebases them onto the latest official upstream release (`b<N>`, at most a few hours behind `master`). If they no longer apply, the run stops and the summary lists the conflicting files: rebase `sd-image-video` by hand and run again.
3. **build** (in parallel, Windows runners):
   - `windows-cpu`: llama-server and tools with all CPU backends (upstream `windows-cpu` recipe, LLVM) and the web UI built from source.
   - `windows-sd`: `sd-server.exe` (unslothai/stable-diffusion.cpp) with CUDA for the RTX 5060 Ti only (sm_120), built directly from the patch's submodule with the same options as its `tools/sd` CMake plus `GGML_NATIVE=OFF`. The result is cached by submodule commit, so it is only rebuilt when that commit changes.
4. **release**: adds `ggml-cuda.dll` and the CUDA 13.5 runtime DLLs from the official `b<N>` release (the patch does not touch ggml, so they are not rebuilt) and publishes a release with the same version and tag as the ggml-org release (`b<N>`, on the same upstream commit) with
   - `llama-<tag>-bin-win-cuda-13.5-x64.zip`: Windows x64 (CUDA 13)
   - `cudart-llama-bin-win-cuda-13.5-x64.zip`: CUDA 13.5 DLLs
   - `sd-patches-<tag>.mbox`: the exact patch series applied

If neither the ggml-org release nor `sd-image-video` changed since the last release, the run ends after `prepare`. If only `sd-image-video` changed, the assets of the existing `b<N>` release are replaced. Use "force" to rebuild anyway. The release notes name the exact upstream and `sd-image-video` commits.

`sd-server.exe` ships with the licenses of what it links (`licenses/`: stable-diffusion.cpp, its ggml, libwebp, libwebm).

## One-time setup

1. **Enable Actions** on the fork: Actions tab, "I understand my workflows, go ahead and enable them".
2. **`SYNC_TOKEN` secret** (to keep `master` synced): create a [fine-grained token](https://github.com/settings/personal-access-tokens/new) for this repository only, with *Actions*, *Contents* and *Workflows* set to *Read and write*, and save it under Settings > Secrets and variables > Actions as `SYNC_TOKEN`. The built-in `GITHUB_TOKEN` cannot push upstream commits that change `.github/workflows`, so it cannot sync `master`. The sync also uses it to disable the upstream workflows (CI, Release, self-hosted runners) in this fork, so a `master` push does not start them.
3. Settings > General > Default branch: `ci`.
