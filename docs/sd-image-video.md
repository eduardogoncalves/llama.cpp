# Image, video and audio generation with llama-server (stable-diffusion.cpp)

`llama-server` router mode (`--models-preset`) can serve text, TTS, image and
video models from a single OpenAI-compatible endpoint. Image and video models
are executed by [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)
`sd-server`, which `llama-server` spawns on demand as a child process (it cannot
be linked in, because stable-diffusion.cpp ships its own patched ggml).

Two variants are supported as git submodules under `tools/sd/`:

| Variant | Submodule | Executable |
| ------- | --------- | ---------- |
| leejet  | `tools/sd/stable-diffusion.cpp-leejet`  (https://github.com/leejet/stable-diffusion.cpp)    | `sd-server-leejet`  |
| unsloth | `tools/sd/stable-diffusion.cpp-unsloth` (https://github.com/unslothai/stable-diffusion.cpp) | `sd-server-unsloth` |

`sd-server` is a copy of the unsloth build when it is enabled (preferred: VRAM
budgeting, runtime model load/unload, `/sdcpp/v1/jobs/{id}/media`), otherwise of leejet.

## Building

Clone with submodules (they are large; nested submodules are required for ggml):

```bash
git clone --recursive https://github.com/ggml-org/llama.cpp
# or, in an existing checkout:
git submodule update --init --recursive tools/sd
```

CMake options:

| Option | Default | Meaning |
| ------ | ------- | ------- |
| `LLAMA_SD_UNSLOTH` | OFF | build `sd-server-unsloth` |
| `LLAMA_SD_LEEJET`  | OFF | build `sd-server-leejet` |
| `LLAMA_SD_BACKEND` | inferred | `CPU`, `CUDA`, `VULKAN`, `HIPBLAS` or `METAL`; inferred from `GGML_CUDA` / `GGML_HIP` / `GGML_VULKAN` / `GGML_METAL` |
| `LLAMA_SD_JOBS`    | 2 | parallel compile jobs of each nested build (stable-diffusion.cpp needs several GB of RAM per job) |

The nested builds are separate CMake projects (own ggml, static link, no pnpm / web UI needed).
The executables are copied into llama.cpp's `bin` directory.

Windows, MSVC + CUDA:

```bat
git submodule update --init --recursive tools/sd
cmake -B build -DGGML_CUDA=ON -DLLAMA_SD_UNSLOTH=ON -DLLAMA_SD_LEEJET=ON
cmake --build build --config Release -j
:: -> build\bin\Release\llama-server.exe, sd-server.exe, sd-server-unsloth.exe, sd-server-leejet.exe
```

Vulkan:

```bat
cmake -B build -DGGML_VULKAN=ON -DLLAMA_SD_UNSLOTH=ON
cmake --build build --config Release -j
```

Linux CPU: `cmake -B build -DLLAMA_SD_UNSLOTH=ON && cmake --build build -j`.

Alternatively, skip the build and drop a prebuilt `sd-server.exe` (from the
stable-diffusion.cpp releases) next to `llama-server.exe`; `llama-server` looks
for `sd-server-unsloth` and `sd-server-leejet` (else a plain `sd-server`) next to its own
executable, or uses the path given by the `sd-server` preset key.

## Which fork serves a model

With both `sd-server-unsloth` and `sd-server-leejet` next to `llama-server`, nothing has to be chosen: every model
family that either fork supports works through the same endpoint. For each model the bridge

1. orders the forks by the family it guesses offline (GGUF `general.architecture` and the file names of `model`,
   `diffusion-model`, `high-noise-diffusion-model`, `llm`): the fork that supports the family first; unsloth first
   for the families both support (more options, runtime unload, raw video download); leejet first for Nucleus-Image, SeedVR2,
   RelayVSR, Kandinsky ImageSR and Ideogram 4.6;
2. runs `--help` of the fork once and drops the generated options (the preset keys) it does not list, logging
   `option --max-ram not supported by sd-server-unsloth, ignored`. The tokens of `sd-args` are never touched;
3. starts it; when it exits before it is ready (unknown model family, missing file, ...), logs the reason and tries the
   next fork. Only when all fail does the model fail to load (the log lists the reason of each fork);
4. remembers the fork that worked: waking up after `--sleep-idle-seconds` starts it directly.

`/v1/models` reports the fork in use in `meta.sd_backend` (`unsloth` or `leejet`). An explicit `sd-server` key
forces that one executable: no fallback, no option filtering. With only one fork installed, that one is used (and
its options are filtered the same way).

Families (from `SDVersion` / model definitions of the two checkouts; "yes" means the model is detected and loaded):

| Family | leejet | unsloth |
| ------ | ------ | ------- |
| SD 1.x / 2.x (+inpaint, pix2pix, tiny, SDXS), SDXL (+inpaint, Vega, SSD-1B), SVD | yes | yes |
| SD3 / SD3.5, FLUX.1 (dev/schnell/fill/controls/Kontext), Flex.2, Chroma, Chroma Radiance | yes | yes |
| FLUX.2 (dev, klein), FLUX.3 (klein) | yes | yes |
| Qwen-Image, Qwen-Image-Edit, Qwen-Image-Layered, Qwen-Image 2.1 | yes | yes |
| Z-Image, Z-Image L2P, Ovis-Image, Anima, HiDream-O1, PixArt | yes | yes |
| Boogu, ERNIE-Image, Lens, MiniT2I, LongCat, PiD, Ideogram 4, SeFi, Krea2, Mage-Flow, SenseNova-U1.5, LLaDA-Image, Ming, MOSS-Image, FIBO2, Iris | yes | yes |
| MiniMax-H3 (video), MiniMax-H3-Image, P-H3-Image | yes | yes |
| Wan 2.1 / 2.2 (T2V, I2V, TI2V, S2V, VACE), LingBot-Video | yes | yes |
| LTX-2.3 / LTX-2.5 (LTXAV), HunyuanVideo 1.5 | yes | yes |
| ESRGAN / MoSR upscalers | yes | yes |
| Cosmos3 (Nano-Sim-Transfer) | no | yes |
| Ideogram 4.6 dev, Nucleus-Image, Kandinsky ImageSR 2.0 | yes | no |
| SeedVR2, RelayVSR (video super-resolution) | yes | no |

The snapshot compared leejet `da36a8e` with unsloth `1cffa3d`; both move fast, re-check `src/model.h` of a fork
when it matters. Besides the families, the command lines differ: only unsloth lists `--ip-adapter`, `--photo-maker`,
`--pulid-*`, `--motion-module`, `--ad-*` (ADetailer), `--slg-scale` / `--skip-layer*`, `--high-noise-*` sampling
options, and has `/sdcpp/v1/models/load|unload` and `/sdcpp/v1/jobs/{id}/media`; only leejet lists `--max-ram`,
`--attn-type`, `--linear-type`, `--api-key`, `--cors-origins`, `--weight-residency-ttl`, DGL scripts. The bridge uses only the endpoints both have (`/sdcpp/v1/capabilities`, `/v1/images/*`,
`/sdcpp/v1/vid_gen`, `jobs/{id}`, `jobs/{id}/cancel`); the raw `jobs/{id}/media` download is used when present, else the
base64 of the job.

## sd-server command line (verified)

| Purpose | Flag |
| ------- | ---- |
| listen address / port | `-l, --listen-ip <ip>` (default 127.0.0.1), `--listen-port <n>` (default 1234) |
| full checkpoint (SD1.x/SDXL/...) | `-m, --model <path>` |
| diffusion model only (Flux, Qwen-Image, Wan, ...) | `--diffusion-model <path>` |
| VAE | `--vae <path>` |
| text encoders | `--clip_l`, `--clip_g`, `--t5xxl`, `--llm` (Qwen/Mistral LLM encoders), `--llm_vision`, `--clip_vision` |
| keep weights in RAM, move to VRAM when needed | `--offload-to-cpu` |
| text encoder / VAE on CPU | `--clip-on-cpu`, `--vae-on-cpu` |
| flash attention | `--flash-attn on\|off\|auto` (older: `--fa`, `--diffusion-fa`, deprecated) |
| threads | `-t, --threads <n>` |
| VRAM budget (GiB) | `--max-vram <n>` |
| VAE tiling | `--vae-tiling` |
| other | `--model-dir <dir>`, `--max-pending-jobs <n>`, `--serve-html-path` |

Both variants load the model given on the command line **before** the HTTP
socket is opened (blocking), so "port accepts connections" (`GET /` returns 200)
means the model is loaded and ready. `GET /v1/models` and `GET /sdcpp/v1/models/status`
report the loaded model. The unsloth variant also supports `POST /sdcpp/v1/models/load|unload`.
sd-server natively exposes `/v1/images/generations`, `/v1/images/edits`,
`/sdapi/v1/*` (A1111-style) and `/sdcpp/v1/{img_gen,vid_gen,jobs/{id},jobs/{id}/cancel}`.
The OpenAI-style `/v1/videos` API is provided by llama-server on top of `/sdcpp/v1/vid_gen`.

## Preset (.ini) examples

A diffusion model is configured like any other model of the preset: `model` is the main file and the
other keys are the **sd-server flags, spelled exactly as sd-server spells them** (copy the names from the
stable-diffusion.cpp docs). The section name is the `model` value used in requests. Paths may be quoted;
booleans are `true` / `false` (rendered as a bare flag for sd-server).

```ini
version = 1

[*]
; shared defaults

[qwen3-8b]
model = D:\models\Qwen3-8B-Q4_K_M.gguf
ctx-size = 8192

[flux-schnell]
model = "D:\models\flux1-schnell-q4_0.gguf"
vae = D:\models\ae.safetensors
clip_l = D:\models\clip_l.safetensors
t5xxl = D:\models\t5xxl_fp16.safetensors
offload-to-cpu = true
steps = 4
cfg-scale = 1.0

[sd-turbo]
; one file with everything: model only
model = D:\models\sd_turbo.safetensors
cfg-scale = 1.0
steps = 1

[qwen-image]
model = D:\models\qwen-image-Q4_K_S.gguf
vae = D:\models\qwen_image_vae.safetensors
llm = D:\models\Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf
offload-to-cpu = true
flash-attn = on

[wan22-ti2v-5b]
model = D:\models\Wan2.2-TI2V-5B-Q8_0.gguf
vae = D:\models\wan2.2_vae.safetensors
t5xxl = D:\models\umt5-xxl-encoder-Q8_0.gguf
offload-to-cpu = true
flash-attn = on
video-frames = 33
fps = 16

[wan22-a14b]
; two experts: low noise = model, high noise = high-noise-diffusion-model
model = D:\models\Wan2.2-T2V-A14B-LowNoise-Q4_K_M.gguf
high-noise-diffusion-model = D:\models\Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf
vae = D:\models\wan_2.1_vae.safetensors
t5xxl = D:\models\umt5-xxl-encoder-Q8_0.gguf
offload-to-cpu = true

[kokoro]
; audio/TTS entries use the existing TTS options
model = D:\models\tts.gguf
```

### Keys

| Key | sd-server flag | Notes |
| --- | --- | --- |
| `model` | `-m` or `--diffusion-model` | `--diffusion-model` when the section also sets `vae`, `taesd`, `clip_l`, `clip_g`, `clip_vision`, `t5xxl`, `llm` or `llm_vision`, or the GGUF is a standalone diffusion model (flux, sd3, wan, qwen_image, ...); `-m` for a full checkpoint (SD1.5, SDXL, SD-Turbo single file). An explicit `diffusion-model` key wins: `model` is then passed as `-m` |
| `threads` | `-t` | only when it differs from the default |
| `flash-attn` | `--flash-attn on\|off` | `auto` is not passed |
| `diffusion-model`, `high-noise-diffusion-model`, `uncond-diffusion-model` | same | standalone diffusion models |
| `vae`, `taesd` (`tae`), `vae-format`, `audio-vae`, `audio-encoder` | same | |
| `clip_l`, `clip_g`, `clip_vision`, `t5xxl`, `llm`, `llm_vision`, `tokenizer`, `embeddings-connectors` | same | the dash spelling (`clip-l`) is accepted too |
| `control-net`, `upscale-model`, `lora-model-dir`, `embd-dir`, `hires-upscalers-dir` | same | |
| `ip-adapter`, `motion-module`, `photo-maker`, `pulid-weights`, `video-frames`, `high-noise-sampling-method`, `max-ram`, `attn-type` | same | exist in only one of the two forks: dropped (with a warning) for the fork that does not list them |
| `type` (weight type, env `LLAMA_ARG_SD_WEIGHT_TYPE`), `tensor-type-rules`, `model-args`, `backend`, `params-backend`, `rpc-servers`, `max-vram`, `conv-direct`, `auto-fit`, `batched-cfg`, `rng`, `sampler-rng`, `prediction`, `lora-apply-mode`, `conditioning-cache-size` | same | runtime |
| `offload-to-cpu`, `clip-on-cpu`, `vae-on-cpu`, `control-net-cpu`, `vae-tiling`, `temporal-tiling`, `taesd-preview-only`, `diffusion-fa`, `sage-attn`, `eager-load`, `disable-prefetch`, `disable-segmented-compute`, `force-sdxl-vae-conv-scale`, `circular`, `circularx`, `circulary`, `hires`, `disable-image-metadata` | same, bare flag | booleans |
| `sampling-method`, `high-noise-sampling-method`, `scheduler`, `sigmas`, `steps`, `high-noise-steps`, `clip-skip`, `cfg-scale`, `img-cfg-scale`, `guidance`, `eta`, `flow-shift`, `moe-boundary`, `strength`, `width`, `height`, `video-frames`, `fps`, `cache-mode`, `cache-option`, `extra-sample-args`, `extra-tiling-args`, `vae-tile-size`, `vae-relative-tile-size`, `vae-tile-overlap` | same | defaults of generation requests |

Every key also has an environment variable `LLAMA_ARG_SD_<NAME>` (name uppercased, `-` to `_`) and is listed
in `llama-server --help` under "stable-diffusion.cpp (image/video models)". Flags that collide with
llama-server options (`--split-mode`, `--mmap`, `--seed`, `--prompt`, ...) are not mapped: put them in `sd-args`.

Optional advanced keys:

- `sd-args`: any other sd-server flags, as one string (double quotes group values with spaces). Appended last.
- `sd-type`: `image` or `video`, overrides the detection of what the model generates.
- `sd-server`: path of the sd-server executable; forces it (see "Which fork serves a model"). Default: `sd-server-unsloth` / `sd-server-leejet` next to llama-server, chosen per model.
- `sd-model`: legacy, same as `model` but always passed as `-m`.

### How a section is recognised as a diffusion model

Any of the keys above (other than `model`, `threads`, `flash-attn`), `sd-args` or `sd-model` is set, or
`model` is a `.safetensors` / `.ckpt` / `.sft` file, or `model` is a GGUF whose `general.architecture` is a
diffusion architecture (flux, flux2, sd1, sd2, sdxl, sd3, chroma, hidream, lumina2, qwen_image, z_image, aura,
pixart, wan, ltxv, hyvid, cosmos, mochi, ...). Anything else is an ordinary llama.cpp model.

Image or video: `sd-type` if set; otherwise, once sd-server runs, its `/sdcpp/v1/capabilities`
(`supported_modes`: `img_gen` / `vid_gen`); before that (and for `/v1/models` while the model is unloaded) a guess
from `high-noise-diffusion-model`, `video-frames`, the GGUF architecture and the file name (wan, ltx, hunyuan video,
cosmos, mochi, ...).

Check the required companion files for each model family in the
[stable-diffusion.cpp docs](https://github.com/leejet/stable-diffusion.cpp/tree/master/docs).

Start the server (one model resident at a time; unload after 5 minutes idle):

```bat
llama-server.exe --host 0.0.0.0 --port 8080 --models-preset D:\models\.ini --models-max 1 --sleep-idle-seconds 300
```

## API examples

The `model` field selects the preset section; the model is loaded on first use.

```bash
# chat
curl http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-8b","messages":[{"role":"user","content":"hi"}]}'

# image generation (b64_json)
curl http://localhost:8080/v1/images/generations -H 'Content-Type: application/json' \
  -d '{"model":"sd-turbo","prompt":"a lighthouse at dusk","size":"512x512","n":1}' \
  | jq -r '.data[0].b64_json' | base64 -d > out.png

# image edit (multipart)
curl http://localhost:8080/v1/images/edits \
  -F model=flux-schnell -F prompt="make it snowy" -F image=@in.png -F size=512x512

# image edit with several reference images, in order (Qwen-Image-Edit, FLUX.2, MiniMax-H3-Image, ...)
curl http://localhost:8080/v1/images/edits \
  -F model=qwen-image -F prompt="put the cat from picture 1 on the sofa of picture 2" \
  -F "image[]=@a.png" -F "image[]=@b.png" -F "mask=@mask.png"

# the same as JSON (images / mask as data URLs or base64; http URLs are not fetched)
curl http://localhost:8080/v1/images/edits -H 'Content-Type: application/json' \
  -d '{"model":"qwen-image","prompt":"...","images":[{"image_url":"data:image/png;base64,..."},{"image_url":"data:image/png;base64,..."}]}'

# video: create, poll, download, delete
curl http://localhost:8080/v1/videos -H 'Content-Type: application/json' \
  -d '{"model":"wan22-ti2v-5b","prompt":"a cat walking","size":"832x480","seconds":"4"}'
curl http://localhost:8080/v1/videos/<id>
curl http://localhost:8080/v1/videos/<id>/content -o out.webm
curl -X DELETE http://localhost:8080/v1/videos/<id>

# voices of a TTS model
curl "http://localhost:8080/v1/audio/voices?model=kokoro"
```

## Limitations

* sd-server has no MP4 encoder: `/v1/videos` returns WebM (built with `SD_WEBM=ON`, the
  default in `tools/sd`), else animated WebP, else AVI. Ask for one with `"output_format"`.

* With `--models-max 1` the text, TTS, image and video models evict each other;
  switching costs a model (re)load.
* Video jobs are kept in memory by `sd-server`; they are lost when the child
  process is unloaded/evicted or `llama-server` exits.
* Image/video generation requires that an `sd-server` executable is available
  (built with `LLAMA_SD_*` or placed next to `llama-server`).
