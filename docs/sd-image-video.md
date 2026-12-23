# Image, video and audio generation with llama-server (stable-diffusion.cpp)

`llama-server` router mode (`--models-preset`) can serve text, TTS, image and
video models from a single OpenAI-compatible endpoint. Image and video models
are executed by [stable-diffusion.cpp](https://github.com/unslothai/stable-diffusion.cpp)
`sd-server`, which `llama-server` spawns on demand as a child process (it cannot
be linked in, because stable-diffusion.cpp ships its own patched ggml).

The [unslothai fork](https://github.com/unslothai/stable-diffusion.cpp) is the supported one. It is a git
submodule at `tools/sd/stable-diffusion.cpp` and builds the `sd-server` executable.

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
| `LLAMA_SD`         | OFF | build `sd-server` |
| `LLAMA_SD_BACKEND` | inferred | `CPU`, `CUDA`, `VULKAN`, `HIPBLAS` or `METAL`; inferred from `GGML_CUDA` / `GGML_HIP` / `GGML_VULKAN` / `GGML_METAL` |
| `LLAMA_SD_JOBS`    | 2 | parallel compile jobs of the nested build (stable-diffusion.cpp needs several GB of RAM per job) |

The nested build is a separate CMake project (own ggml, static link, no pnpm / web UI needed).
`sd-server[.exe]` (and any DLLs) are copied into llama.cpp's `bin` directory.

Windows, MSVC + CUDA:

```bat
git submodule update --init --recursive tools/sd
cmake -B build -DGGML_CUDA=ON -DLLAMA_SD=ON
cmake --build build --config Release -j
:: -> build\bin\Release\llama-server.exe, sd-server.exe
```

Vulkan:

```bat
cmake -B build -DGGML_VULKAN=ON -DLLAMA_SD=ON
cmake --build build --config Release -j
```

Linux CPU: `cmake -B build -DLLAMA_SD=ON && cmake --build build -j`.

Alternatively, skip the build and drop a prebuilt unsloth `sd-server.exe` (from the
[releases](https://github.com/unslothai/stable-diffusion.cpp/releases)) next to `llama-server.exe`;
`llama-server` looks for `sd-server[.exe]` next to its own executable, or uses the path given by the
`sd-server` preset key / `--sd-server`.

## Supported model families

Everything the unsloth fork detects and loads (see its `docs/` and `README.md` for the companion files each
family needs):

- SD 1.x / 2.x (+inpaint, pix2pix, tiny, SDXS), SDXL (+inpaint, Vega, SSD-1B), SVD, AnimateDiff
- SD3 / SD3.5, FLUX.1 (dev, schnell, fill, controls, Kontext), Flex.2, Chroma, Chroma Radiance
- FLUX.2 (dev, klein), FLUX.3 (klein)
- Qwen-Image, Qwen-Image-Edit, Qwen-Image-Layered, Qwen-Image 2.1
- Z-Image, Ovis-Image, Anima, HiDream-O1, PixArt, and the other image families of the fork (Ideogram 4, MiniMax-H3-Image, P-H3-Image, ...)
- Video: Wan 2.1 / 2.2 (T2V, I2V, TI2V, S2V, VACE), LingBot-Video, LTX-2.3 / 2.5, HunyuanVideo 1.5, MiniMax-H3, Cosmos3
- ESRGAN / MoSR upscalers
- Extras: IP-Adapter, PhotoMaker, PuLID, ADetailer (`--ad-*`), VRAM budgeting (`--max-vram`),
  runtime `/sdcpp/v1/models/load|unload`

The bridge uses `/sdcpp/v1/capabilities`, `/v1/images/*`, `/sdcpp/v1/vid_gen`, `jobs/{id}` and `jobs/{id}/cancel`;
the raw `jobs/{id}/media` download is used when present, else the base64 of the job.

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

sd-server loads the model given on the command line **before** the HTTP
socket is opened (blocking), so "port accepts connections" (`GET /` returns 200)
means the model is loaded and ready. `GET /v1/models` and `GET /sdcpp/v1/models/status`
report the loaded model.It also supports `POST /sdcpp/v1/models/load|unload`.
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
| `ip-adapter`, `motion-module`, `photo-maker`, `pulid-weights`, `video-frames`, `high-noise-sampling-method` | same | |
| `type` (weight type, env `LLAMA_ARG_SD_WEIGHT_TYPE`), `tensor-type-rules`, `model-args`, `backend`, `params-backend`, `rpc-servers`, `max-vram`, `conv-direct`, `auto-fit`, `batched-cfg`, `rng`, `sampler-rng`, `prediction`, `lora-apply-mode`, `conditioning-cache-size` | same | runtime |
| `offload-to-cpu`, `clip-on-cpu`, `vae-on-cpu`, `control-net-cpu`, `vae-tiling`, `temporal-tiling`, `taesd-preview-only`, `diffusion-fa`, `sage-attn`, `eager-load`, `disable-prefetch`, `disable-segmented-compute`, `force-sdxl-vae-conv-scale`, `circular`, `circularx`, `circulary`, `hires`, `disable-image-metadata` | same, bare flag | booleans |
| `sampling-method`, `high-noise-sampling-method`, `scheduler`, `sigmas`, `steps`, `high-noise-steps`, `clip-skip`, `cfg-scale`, `img-cfg-scale`, `guidance`, `eta`, `flow-shift`, `moe-boundary`, `strength`, `width`, `height`, `video-frames`, `fps`, `cache-mode`, `cache-option`, `extra-sample-args`, `extra-tiling-args`, `vae-tile-size`, `vae-relative-tile-size`, `vae-tile-overlap` | same | defaults of generation requests |

Every key also has an environment variable `LLAMA_ARG_SD_<NAME>` (name uppercased, `-` to `_`) and is listed
in `llama-server --help` under "stable-diffusion.cpp (image/video models)". Flags that collide with
llama-server options (`--split-mode`, `--mmap`, `--seed`, `--prompt`, ...) are not mapped: put them in `sd-args`.

Optional advanced keys:

- `sd-args`: any other sd-server flags, as one string (double quotes group values with spaces). Appended last.
- `sd-type`: `image` or `video`, overrides the detection of what the model generates.
- `sd-server`: path of the sd-server executable; default: `sd-server[.exe]` next to llama-server.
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
[stable-diffusion.cpp docs](https://github.com/unslothai/stable-diffusion.cpp/tree/main/docs).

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

# image generation, a link instead of base64 (see "Image links"); add "async":true to get a job id instead (see "Async image generation")
curl http://localhost:8080/v1/images/generations -H 'Content-Type: application/json' \
  -d '{"model":"sd-turbo","prompt":"a lighthouse at dusk","response_format":"url"}'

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

## Request fields: sampling and native options

`sd-server` itself reads only `prompt`, `n`, `size` and `output_format` from an image request; its other
options travel in the prompt as `<sd_cpp_extra_args>{json}</sd_cpp_extra_args>`. `llama-server` builds that
tag for you from the fields below, in JSON bodies and in multipart forms (form values are strings and are
converted; a wrong type is a 400). They are taken off the body before it is forwarded.
Anything not in the table goes in `extra_body` (a JSON object, or a JSON string in a form), which is merged
over these fields (it wins on conflict, `sample_params` and `guidance` are merged key by key).

| Field (aliases) | Images (`/v1/images/generations`, `/edits`) | Videos (`/v1/videos`) | Native key |
| --- | --- | --- | --- |
| `steps` (`sample_steps`) | yes | yes | `sample_params.sample_steps` (integer) |
| `cfg_scale` (`txt_cfg`) | yes | yes | `sample_params.guidance.txt_cfg` |
| `img_cfg_scale` (`img_cfg`) | yes | yes | `sample_params.guidance.img_cfg` |
| `guidance` (`distilled_guidance`) | yes | yes | `sample_params.guidance.distilled_guidance` |
| `sampler_name` (`sample_method`, `sampling_method`) | yes | yes | `sample_params.sample_method` (string, checked by sd-server) |
| `scheduler` | yes | yes | `sample_params.scheduler` |
| `sigmas` (`custom_sigmas`) | yes | yes | `sample_params.custom_sigmas` (see below) |
| `flow_shift`, `eta` | yes | yes | `sample_params.flow_shift`, `sample_params.eta` |
| `seed` | yes | yes | `seed` (integer) |
| `negative_prompt` | yes | yes | `negative_prompt` |
| `clip_skip` | yes | yes | `clip_skip` |
| `strength` | yes (edits) | no | `strength` |
| `width` + `height` | only when `size` is absent | yes | `size` |

`sigmas` is an array of numbers (`[1.0, 0.5, 0.0]`), a comma separated string (`"1.0,0.5,0.0"`) or the name of
one of the presets of `sd-cli --sigmas` (`minimax-h3-image`, `qwen-image-2.1-turbo`, `p-h3-image`,
`hyperflow-h3-flash-4`, `-6`, `-8`). The native JSON accepts numbers only, so `llama-server` expands the name.
Defaults for requests that omit a field come from the preset (`.ini`) keys, for example `sigmas = minimax-h3-image`.

```bash
curl http://localhost:8080/v1/images/generations -H 'Content-Type: application/json' -d '{
  "model": "minimax-h3", "prompt": "a cat", "size": "1024x1024",
  "steps": 6, "cfg_scale": 1.0, "sampler_name": "euler", "sigmas": "minimax-h3-image",
  "response_format": "url", "async": true }'
```

> `sampler_name` and `scheduler` take the sd.cpp names (`euler`, `euler_a`, `dpm++2m`, `dpm++2m_sde`, `karras`, ...). A1111 / ComfyUI spellings such as `dpmpp_2m`, `DPM++ 2M`, `euler_ancestral` or `Euler a` are mapped to them; an unknown name is a 400 error (sd-server would silently fall back to the model's default sampler).

## Image links (`response_format: "url"`)

`/v1/images/generations` and `/v1/images/edits` accept `"response_format": "url"` (OpenAI standard) next to the
default `b64_json`. The images are written to the media folder and the answer holds `data[i].url` instead of
`b64_json`; other fields of the entries (`revised_prompt`, ...) are kept.

```bash
curl http://localhost:8080/v1/images/generations -H 'Content-Type: application/json' \
  -d '{"model":"sd-turbo","prompt":"a lighthouse at dusk","response_format":"url"}'
# {"created":...,"data":[{"url":"http://localhost:8080/v1/media/3f0c...e1.png"}]}
curl http://localhost:8080/v1/media/3f0c...e1.png -o out.png
```

* Files are named `<random 128-bit hex>.<png|jpeg|webp>` and written atomically (temp file + rename).
* `GET /v1/media/{name}` is served by the router itself (no model is loaded for it) and by plain instances. Only
  names of that form are served (no paths, no other files). It needs the API key like every other endpoint
  (`--api-key`); only `/health` is public, so a browser `<img src>` cannot fetch a link when a key is set.
* Options (also in a preset, or as env variables):
  * `--media-dir PATH` / `LLAMA_ARG_MEDIA_DIR`: the folder, created when missing. Default: `media` next to the
    `llama-server` executable (the router and its children agree on it without being told).
  * `--media-base-url URL` / `LLAMA_ARG_MEDIA_BASE_URL`: base of the absolute links, e.g. `https://llm.example.com`.
    Without it the base comes from the request: `X-Forwarded-Proto` / `X-Forwarded-Host`, else the `Host` header
    (`https` when the server runs with `--ssl-*`, else `http`). The router adds `X-Forwarded-Host` /
    `X-Forwarded-Proto` to the requests it proxies when the client did not send them, so the links name the
    address the client used. A reverse proxy in front should set them (or use `--media-base-url`).
  * `--media-ttl SECONDS` / `LLAMA_ARG_MEDIA_TTL`: delete media files older than this (default `0`: keep forever).
    The check runs at most once a minute, when a file is written or requested and while an sd model runs; a file
    past its time is never served.
* Finished **videos** are written to the same folder as soon as they are done, by the server itself: nobody has to
  poll or download them. The file is `<32 hex>.<webm|mp4|avi>` next to a `<32 hex>.meta` record (the video object). The
  name is derived from the video id, so `GET /v1/videos/{id}`, `GET /v1/videos/{id}/content` and
  `DELETE /v1/videos/{id}` keep working after the model went to sleep, was evicted by `--models-max`, or the server
  was restarted, as long as the file exists, and they never load the model. `GET /v1/videos?model=...` lists them too.
  `--media-ttl` applies to them like to images, and `DELETE` removes the file. A video object of a stored video has a
  `file` field with the name of the file.
* `response_format: "url"` is not available for `/v1/videos` (it has `/v1/videos/{id}/content`).

## Async image generation (extension)

Not part of the OpenAI API: add `"async": true` (JSON, or the form field `async=true`/`1`) to an image
generation or edit and the answer is `202 Accepted` at once, with a job to poll. It works with both response
formats (`b64_json` or `url`, as given in the request) and with all the options of the synchronous call,
including several reference images.

```bash
curl -i http://localhost:8080/v1/images/generations -H 'Content-Type: application/json' \
  -d '{"model":"minimax-h3","prompt":"a lighthouse","response_format":"url","async":true}'
# 202 {"id":"img_6d696e6d61782d6833_6b28590c0000","object":"image.generation","model":"minimax-h3",
#      "status":"queued","progress":0,"created_at":1797806348,"completed_at":null,"error":null}

curl http://localhost:8080/v1/images/img_6d69..._6b28590c0000     # poll
# {"id":...,"status":"completed","progress":100,"completed_at":...,"error":null,"data":[{"url":"..."}]}

curl "http://localhost:8080/v1/images?model=minimax-h3"           # list of the jobs (without data)
curl -X DELETE http://localhost:8080/v1/images/img_6d69..._6b28590c0000
# {"id":...,"object":"image.generation.deleted","deleted":true}
```

* `status` is `queued` (waiting for a running generation: sd-server makes one image at a time), `in_progress`,
  `completed` or `failed` (`error` is `{"code","message"}`). `progress` is `0` while it runs and `100` when done;
  the synchronous API of sd-server has no step counter, use `/v1/videos` for models with progress.
* The id names the model, so the router finds it without a `model` field. `GET /v1/images` needs `?model=`.
* DELETE cancels a job that has not started, and forgets a running one (best effort: sd-server may finish the
  image it started, its result is dropped). Finished jobs are forgotten after 10 minutes.
* While a job runs the model is not evicted (`--models-max`) and does not go to sleep
  (`--sleep-idle-seconds`). Finished jobs live in the memory of the model's process: with `b64_json` the result
  is lost when the model is unloaded, with `"response_format":"url"` the files stay in the media folder.

## Limitations

* sd-server has no MP4 encoder: `/v1/videos` returns WebM (built with `SD_WEBM=ON`, the
  default in `tools/sd`), else animated WebP, else AVI. Ask for one with `"output_format"`.

* With `--models-max 1` the text, TTS, image and video models evict each other;
  switching costs a model (re)load.
* Video jobs are kept in memory by `sd-server`; they are lost when the child
  process is unloaded/evicted or `llama-server` exits.
* Image/video generation requires that an `sd-server` executable is available
  (built with `LLAMA_SD=ON` or placed next to `llama-server`).
