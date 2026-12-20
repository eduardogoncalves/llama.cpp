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
// accepted: the flags the sd-server in use lists in its --help; a generated option it does not list is left out
// and its flag is appended to `dropped`. The tokens of --sd-args are never touched.
std::vector<std::string> server_sd_build_args(const common_params & params,
                                              const std::set<std::string> * accepted = nullptr,
                                              std::vector<std::string> * dropped = nullptr);

// split a command line like a shell would, minus the escapes: whitespace separates, "double" or 'single'
// quotes group, a backslash is a plain character (Windows paths)
std::vector<std::string> server_sd_split_args(const std::string & str);

// an sd-server executable that can serve the model; name is the fork ("unsloth", "leejet") or "custom"
struct server_sd_candidate {
    std::string name;
    std::string exe;
};

// the sd-servers to try, in order: --sd-server alone when given; else sd-server-unsloth and sd-server-leejet next
// to the running binary, the fork that supports the model family first (see docs/sd-image-video.md); else a plain
// sd-server next to it. Empty when none exists.
std::vector<server_sd_candidate> server_sd_find_servers(const common_params & params);

// ids of the video objects carry the model they belong to, so the router can route GET /v1/videos/{id}
// that has no model field: "video_<hex(model name)>_<job id of sd-server>"
std::string server_sd_make_video_id(const std::string & model, const std::string & job_id);
// the model name of a video id, empty if the id is malformed
std::string server_sd_video_id_model(const std::string & video_id);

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
