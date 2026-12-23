#pragma once

#include "common.h"
#include "server-common.h"
#include "server-http.h"

#include <functional>
#include <set>
#include <string>
#include <vector>

// Image and video generation through stable-diffusion.cpp.
//
// A router model with an sd option (sd-args, sd-model, vae, clip_l, ...) or a diffusion model file is an "sd model". Its child process (role SERVER_ROLE_SD)
// is a thin bridge: it runs an sd-server as a grandchild on a private port, serves the OpenAI-style
// image and video API on the port the router gave it, and kills the grandchild when it goes idle
// (--sleep-idle-seconds) or when the router asks it to exit.

// true if the options make this model an sd model: any stable-diffusion.cpp option (sd-args, sd-model, vae,
// clip_l, ...), a checkpoint file (.safetensors, .ckpt, .sft) or a GGUF with a diffusion architecture as `model`
bool server_sd_enabled(const common_params & params);

// "image" or "video": --sd-type, else guessed offline from the options and from the architecture / name of the
// model; the sd child corrects it from the capabilities of sd-server once that runs
std::string server_sd_guess_type(const common_params & params);

// the arguments of sd-server for the model, without the executable and the listen address: `model` becomes -m or
// --diffusion-model, then threads, flash-attn, the sd options in order and the tokens of --sd-args last.
std::vector<std::string> server_sd_build_args(const common_params & params);

// split a command line like a shell would, minus the escapes: whitespace separates, "double" or 'single'
// quotes group, a backslash is a plain character (Windows paths)
std::vector<std::string> server_sd_split_args(const std::string & str);

// the sd-server executable: --sd-server when given, else sd-server[.exe] next to the running binary.
// Empty when none exists.
std::string server_sd_find_server(const common_params & params);

// ids of the video objects carry the model they belong to, so the router can route GET /v1/videos/{id}
// that has no model field: "video_<hex(model name)>_<job id of sd-server>"
// the ids of the async image jobs are the same with the prefix "img_": "img_<hex(model name)>_<job id>"
std::string server_sd_make_video_id(const std::string & model, const std::string & job_id);
// the model name of a video or image job id, empty if the id is malformed
std::string server_sd_job_id_model(const std::string & id);

// generated media files (response_format = url): the folder, --media-dir or "media" next to llama-server
std::string server_media_dir(const common_params & params);
// GET /v1/media/{name}: serves a file of the media folder, no model involved (router, instance and sd child)
server_http_res_ptr server_media_get(const common_params & params, const server_http_req & req);

// a finished video that is stored in the media folder: GET /v1/videos/{id}, its /content, or DELETE (del).
// Needs no model (router, instance and sd child). Returns null when the video is not stored.
server_http_res_ptr server_sd_stored_video(const common_params & params, const server_http_req & req, bool content, bool del);
// the stored videos of one model (its alias), as video objects
std::vector<json> server_sd_list_stored(const common_params & params, const std::string & alias);

// what /v1/models advertises for --sd-type
json server_sd_architecture(const std::string & sd_type);

// serves the sd model until the router asks to exit
// wrap: the exception to error response wrapper of the handlers
// set_shutdown_handler: gets the function that stops the server, for the signal handlers
int server_run_sd(
        common_params & params,
        server_role & role,
        const std::function<server_http_context::handler_t(server_http_context::handler_t)> & wrap,
        const std::function<void(std::function<void(int)>)> & set_shutdown_handler);
