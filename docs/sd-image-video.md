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
for `sd-server`, `sd-server-unsloth` and `sd-server-leejet` next to its own
executable, or uses the path given by the `sd-server` preset key.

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

Keys: `sd-type` (`image` or `video`), `sd-model` (primary model file, passed as
`-m` or `--diffusion-model`), `sd-args` (extra sd-server flags), `sd-server`
(optional path of the sd-server executable). The section name is the `model` value used in requests.

```ini
version = 1

[*]
; shared defaults

[qwen3-8b]
model = D:\models\Qwen3-8B-Q4_K_M.gguf
ctx-size = 8192

[flux-schnell]
sd-type = image
sd-model = D:\models\flux1-schnell-q4_k.gguf
sd-args = --vae D:\models\ae.safetensors --clip_l D:\models\clip_l.safetensors --t5xxl D:\models\t5xxl_fp16.safetensors --offload-to-cpu --flash-attn on

[sd-turbo]
sd-type = image
sd-model = D:\models\sd_turbo.safetensors
sd-args = --flash-attn on

[sdxl]
sd-type = image
sd-model = D:\models\sd_xl_base_1.0.safetensors
sd-args = --vae D:\models\sdxl_vae.safetensors --vae-tiling

[qwen-image]
sd-type = image
sd-model = D:\models\qwen-image-Q4_K_S.gguf
sd-args = --vae D:\models\qwen_image_vae.safetensors --llm D:\models\Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf --offload-to-cpu --flash-attn on

[wan22-ti2v-5b]
sd-type = video
sd-model = D:\models\Wan2.2-TI2V-5B-Q8_0.gguf
sd-args = --vae D:\models\wan2.2_vae.safetensors --t5xxl D:\models\umt5-xxl-encoder-Q8_0.gguf --offload-to-cpu --flash-attn on

[kokoro]
; audio/TTS entries use the existing TTS options
model = D:\models\tts.gguf
```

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
