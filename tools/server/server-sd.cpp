#include "server-sd.h"

#include "server-common.h"
#include "server-http.h"
#include "server-models.h" // server_http_proxy

#include "base64.hpp"
#include "build-info.h"
#include "http.h"
#include "log.h"
#include "subproc.h"

#include <cpp-httplib/httplib.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstring>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <thread>

namespace fs = std::filesystem;

//
// helpers shared with the router
//

static bool sd_has_opt(const common_params & params, const char * name) {
    for (const auto & kv : params.sd_opts) {
        if (kv.first == name) {
            return true;
        }
    }
    return false;
}

static std::string sd_lower(std::string s) {
    for (auto & c : s) {
        c = (char) std::tolower((unsigned char) c);
    }
    return s;
}

static bool sd_ends_with(const std::string & s, const char * suffix) {
    const size_t n = strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

// general.architecture of the GGUF diffusion models that sd.cpp loads (ComfyUI-GGUF naming and the like); a text
// model never has one of these. standalone: the file holds only the diffusion model, no text encoder / VAE
struct sd_arch_info {
    const char * name;
    bool         standalone;
    bool         video;
};

static const sd_arch_info SD_ARCHS[] = {
    { "sd1",          false, false }, { "sd2",           false, false }, { "sd",             false, false },
    { "sdxl",         false, false }, { "sd3",           true,  false }, { "flux",           true,  false },
    { "flux2",        true,  false }, { "chroma",        true,  false }, { "hidream",        true,  false },
    { "lumina2",      true,  false }, { "qwen_image",    true,  false }, { "qwen-image",     true,  false },
    { "z_image",      true,  false }, { "zimage",        true,  false }, { "aura",           true,  false },
    { "pixart",       true,  false }, { "ovis",          true,  false }, { "anima",          true,  false },
    { "wan",          true,  true  }, { "wan2",          true,  true  }, { "ltxv",           true,  true  },
    { "ltx",          true,  true  }, { "hyvid",         true,  true  }, { "hunyuan_video",  true,  true  },
    { "hunyuanvideo", true,  true  }, { "cosmos",        true,  true  }, { "mochi",          true,  true  },
    { "svd",          true,  true  },
};

static const sd_arch_info * sd_find_arch(const std::string & arch) {
    const std::string a = sd_lower(arch);
    for (const auto & info : SD_ARCHS) {
        if (a == info.name) {
            return &info;
        }
    }
    return nullptr;
}

// the path of the model: a preset value may be quoted ("D:\\my models\\x.gguf"); --sd-model is the fallback
static std::string sd_model_path(const common_params & params) {
    std::string path = !params.model.path.empty() ? params.model.path : params.sd_model;
    if (path.size() >= 2 && (path.front() == '"' || path.front() == '\'') && path.back() == path.front()) {
        path = path.substr(1, path.size() - 2);
    }
    return path;
}

static bool sd_is_gguf(const std::string & path) {
    return sd_ends_with(sd_lower(path), ".gguf");
}

// the file formats llama.cpp cannot load: only sd.cpp reads them
static bool sd_is_checkpoint_file(const std::string & path) {
    const std::string p = sd_lower(path);
    return sd_ends_with(p, ".safetensors") || sd_ends_with(p, ".ckpt") || sd_ends_with(p, ".sft");
}

// the diffusion architecture of a GGUF file, null for a text model, a projector or an unreadable file
static const sd_arch_info * sd_model_arch(const common_params & params) {
    const std::string path = params.model.path.empty() ? std::string() : sd_model_path(params);
    if (path.empty() || !sd_is_gguf(path)) {
        return nullptr;
    }
    return sd_find_arch(common_get_gguf_info(path).arch);
}

bool server_sd_enabled(const common_params & params) {
    if (!params.sd_args.empty() || !params.sd_model.empty() || !params.sd_opts.empty()) {
        return true;
    }
    // the weights themselves tell: a file that llama.cpp cannot load, or a diffusion GGUF
    return (!params.model.path.empty() && sd_is_checkpoint_file(sd_model_path(params))) || sd_model_arch(params) != nullptr;
}

// model names that mean video when nothing else tells
static bool sd_name_is_video(const std::string & path) {
    const std::string p = sd_lower(path);
    for (const char * k : { "wan", "ltx", "hunyuanvideo", "hunyuan_video", "hyvid", "cosmos", "mochi", "svd", "video", "vid_" }) {
        if (p.find(k) != std::string::npos) {
            return true;
        }
    }
    return false;
}

std::string server_sd_guess_type(const common_params & params) {
    if (!params.sd_type.empty()) {
        return params.sd_type;
    }
    if (sd_has_opt(params, "high-noise-diffusion-model") || sd_has_opt(params, "video-frames")) {
        return "video";
    }
    if (const sd_arch_info * a = sd_model_arch(params)) {
        return a->video ? "video" : "image";
    }
    for (const char * key : { "diffusion-model" }) {
        for (const auto & kv : params.sd_opts) {
            if (kv.first == key && sd_name_is_video(fs::path(kv.second).filename().string())) {
                return "video";
            }
        }
    }
    return sd_name_is_video(fs::path(sd_model_path(params)).filename().string()) ? "video" : "image";
}

std::vector<std::string> server_sd_build_args(const common_params & params, const std::set<std::string> * accepted, std::vector<std::string> * dropped) {
    std::vector<std::string> args;
    // a generated option the sd-server in use does not list is left out
    auto add = [&](const std::string & flag, const std::string & value, bool has_value) {
        if (accepted && !accepted->count(flag)) {
            if (dropped) {
                dropped->push_back(flag);
            }
            return;
        }
        args.push_back(flag);
        if (has_value) {
            args.push_back(value);
        }
    };

    // the model: a full checkpoint is -m, a standalone diffusion model --diffusion-model
    const std::string model = sd_model_path(params);
    if (!model.empty()) {
        bool standalone = false;
        if (params.model.path.empty()) {
            standalone = false; // sd-model: always -m, as documented
        } else if (sd_has_opt(params, "diffusion-model")) {
            standalone = false; // the explicit diffusion model wins, model is the full checkpoint
        } else {
            for (const char * k : { "vae", "taesd", "tae", "clip_l", "clip_g", "clip_vision", "t5xxl", "llm", "llm_vision" }) {
                standalone = standalone || sd_has_opt(params, k);
            }
            if (const sd_arch_info * a = sd_model_arch(params)) {
                standalone = standalone || a->standalone;
            }
        }
        add(standalone ? "--diffusion-model" : "-m", model, true);
    }

    if (params.cpuparams.n_threads > 0 && params.cpuparams.n_threads != common_cpu_get_num_math()) {
        add("-t", std::to_string(params.cpuparams.n_threads), true);
    }
    if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_ENABLED || params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
        add("--flash-attn", params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_ENABLED ? "on" : "off", true);
    }

    for (const auto & [name, value] : params.sd_opts) {
        add("--" + name, value, !value.empty());
    }

    const std::vector<std::string> extra = server_sd_split_args(params.sd_args);
    args.insert(args.end(), extra.begin(), extra.end());
    return args;
}

std::vector<std::string> server_sd_split_args(const std::string & str) {
    std::vector<std::string> out;
    std::string cur;
    bool in_arg = false; // an empty quoted string is still an argument
    char quote  = 0;
    for (char c : str) {
        if (quote) {
            if (c == quote) {
                quote = 0;
            } else {
                cur += c;
            }
        } else if (c == '"' || c == '\'') {
            quote  = c;
            in_arg = true;
        } else if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            if (in_arg) {
                out.push_back(std::move(cur));
                cur.clear();
                in_arg = false;
            }
        } else {
            cur += c;
            in_arg = true;
        }
    }
    if (quote) {
        throw std::invalid_argument("--sd-args: unterminated quote");
    }
    if (in_arg) {
        out.push_back(std::move(cur));
    }
    return out;
}

// the family of the model tells which fork can load it: the lower case names of the model files and the
// architecture of the GGUF
static std::string sd_family_hint(const common_params & params) {
    std::string h = sd_lower(fs::path(sd_model_path(params)).filename().string());
    if (const sd_arch_info * a = sd_model_arch(params)) {
        h += " " + std::string(a->name);
    }
    for (const auto & kv : params.sd_opts) {
        if (kv.first == "diffusion-model" || kv.first == "high-noise-diffusion-model" || kv.first == "llm" || kv.first == "model") {
            h += " " + sd_lower(fs::path(kv.second).filename().string());
        }
    }
    return h;
}

// families that only leejet/stable-diffusion.cpp has (unsloth first for the others: --max-vram, layer split)
static bool sd_family_leejet_only(const std::string & hint) {
    for (const char * k : { "nucleus", "seedvr", "relay_vsr", "relayvsr", "relay-vsr", "kandinsky" }) {
        if (hint.find(k) != std::string::npos) {
            return true;
        }
    }
    if (hint.find("ideogram") != std::string::npos) {
        for (const char * k : { "4.6", "4_6", "4-6", "46" }) {
            if (hint.find(k) != std::string::npos) {
                return true;
            }
        }
    }
    return false;
}

std::vector<server_sd_candidate> server_sd_find_servers(const common_params & params) {
    if (!params.sd_server.empty()) {
        return { { "custom", params.sd_server } };
    }
#ifdef _WIN32
    static const char * ext = ".exe";
#else
    static const char * ext = "";
#endif
    std::vector<server_sd_candidate> out;
    try {
        const fs::path dir = get_server_exec_path().parent_path();
        auto find = [&](const char * name) {
            const fs::path p = dir / (std::string(name) + ext);
            return fs::exists(p) ? p.string() : std::string();
        };
        const std::string unsloth = find("sd-server-unsloth");
        const std::string leejet  = find("sd-server-leejet");
        if (!unsloth.empty()) {
            out.push_back({ "unsloth", unsloth });
        }
        if (!leejet.empty()) {
            if (out.empty() || !sd_family_leejet_only(sd_family_hint(params))) {
                out.push_back({ "leejet", leejet });
            } else {
                out.insert(out.begin(), { "leejet", leejet });
            }
        }
        if (out.empty()) {
            const std::string plain = find("sd-server");
            if (!plain.empty()) {
                out.push_back({ "sd-server", plain });
            }
        }
    } catch (const std::exception & e) {
        SRV_WRN("failed to look for sd-server next to llama-server: %s\n", e.what());
    }
    return out;
}

static std::string hex_encode(const std::string & s) {
    static const char * digits = "0123456789abcdef";
    std::string out;
    for (unsigned char c : s) {
        out += digits[c >> 4];
        out += digits[c & 15];
    }
    return out;
}

static bool hex_decode(const std::string & s, std::string & out) {
    auto val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        return -1;
    };
    if (s.empty() || s.size() % 2 != 0) {
        return false;
    }
    out.clear();
    for (size_t i = 0; i < s.size(); i += 2) {
        const int hi = val(s[i]);
        const int lo = val(s[i + 1]);
        if (hi < 0 || lo < 0) {
            return false;
        }
        out += (char) (hi * 16 + lo);
    }
    return true;
}

std::string server_sd_make_video_id(const std::string & model, const std::string & job_id) {
    return "video_" + hex_encode(model) + "_" + job_id;
}

// returns the model name and the sd-server job id of a video id
static bool parse_video_id(const std::string & id, std::string & model, std::string & job_id) {
    static const std::string prefix = "video_";
    if (id.compare(0, prefix.size(), prefix) != 0) {
        return false;
    }
    const size_t sep = id.find('_', prefix.size());
    if (sep == std::string::npos || sep + 1 >= id.size()) {
        return false;
    }
    if (!hex_decode(id.substr(prefix.size(), sep - prefix.size()), model)) {
        return false;
    }
    job_id = id.substr(sep + 1);
    return true;
}

std::string server_sd_video_id_model(const std::string & video_id) {
    std::string model, job_id;
    return parse_video_id(video_id, model, job_id) ? model : "";
}

json server_sd_architecture(const std::string & sd_type) {
    // image input: /v1/images/edits and the reference image of a video
    return server_model_architecture_json(true, false, false, { sd_type == "video" ? "video" : "image" });
}

//
// the sd-server grandchild
//

namespace {

constexpr int     SD_START_TIMEOUT_S  = 1800;  // a first start may download or convert files
constexpr int64_t SD_RETAIN_DONE_MS   = 600000; // sd-server keeps a finished job for 10 minutes (--completed-ttl-seconds)
constexpr int     SD_TAIL_LINES       = 20;

struct sd_proc {
    server_subproc sp;
    std::thread    log_thread;
    std::atomic<bool> stop{false};
    std::mutex     tail_mutex;
    std::deque<std::string> tail; // last lines, for the error message when it dies

    // forward the output of sd-server to our stderr, the router shows it with the model's log
    void start_log_thread() {
        log_thread = std::thread([this]() {
            std::string buf[SERVER_SUBPROC_STREAMS];
            char chunk[4096];
            auto emit = [this](const std::string & line) {
                fprintf(stderr, "[sd-server] %s\n", line.c_str());
                std::lock_guard<std::mutex> lk(tail_mutex);
                tail.push_back(line);
                if (tail.size() > SD_TAIL_LINES) {
                    tail.pop_front();
                }
            };
            while (!stop.load()) {
                bool any = false;
                for (int i = 0; i < SERVER_SUBPROC_STREAMS; i++) {
                    while (true) {
                        const int n = sp.read_output((server_subproc_stream) i, chunk, sizeof(chunk));
                        if (n <= 0) {
                            break;
                        }
                        any = true;
                        buf[i].append(chunk, (size_t) n);
                        size_t nl;
                        while ((nl = buf[i].find('\n')) != std::string::npos) {
                            std::string line = buf[i].substr(0, nl);
                            if (!line.empty() && line.back() == '\r') {
                                line.pop_back();
                            }
                            emit(line);
                            buf[i].erase(0, nl + 1);
                        }
                        if (buf[i].size() > 65536) {
                            buf[i].clear();
                        }
                    }
                }
                if (sp.output_closed()) {
                    break;
                }
                if (!any) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                }
            }
            for (auto & b : buf) {
                if (!b.empty()) {
                    emit(b);
                }
            }
        });
    }

    std::string tail_str() {
        std::lock_guard<std::mutex> lk(tail_mutex);
        std::string s;
        for (const auto & l : tail) {
            s += l + "\n";
        }
        return s;
    }

    void kill() {
        stop.store(true);
        sp.terminate();
        if (log_thread.joinable()) {
            log_thread.join();
        }
        sp.join();
    }

    ~sd_proc() {
        kill();
    }
};

struct sd_reply {
    int         status = 0; // 0: no answer
    std::string body;
    std::string content_type;
    std::string error;
};

// short synchronous call to the sd-server of this bridge
sd_reply sd_call(int port, const std::string & method, const std::string & path, const std::string & body = "", int timeout_s = 60) {
    httplib::Client cli("127.0.0.1", port);
    cli.set_connection_timeout(5, 0);
    cli.set_read_timeout(timeout_s, 0);
    cli.set_write_timeout(timeout_s, 0);
    sd_reply out;
    auto fill = [&out](httplib::Result r) {
        if (!r) {
            out.error = httplib::to_string(r.error());
            return;
        }
        out.status       = r->status;
        out.body         = std::move(r->body);
        out.content_type = r->get_header_value("Content-Type");
    };
    if (method == "GET") {
        fill(cli.Get(path));
    } else {
        fill(cli.Post(path, body, "application/json"));
    }
    return out;
}

json sd_error(int status, const std::string & message, const std::string & type) {
    return json {{"error", {
        {"code",    status},
        {"message", message},
        {"type",    type},
    }}};
}

server_http_res_ptr make_res(int status, const json & data) {
    auto res = std::make_unique<server_http_res>();
    res->status = status;
    res->data   = safe_json_to_str(data);
    return res;
}

server_http_res_ptr make_err(int status, const std::string & message) {
    const char * type = status == 404 ? "not_found_error"
                      : status == 409 ? "conflict_error"
                      : status == 503 ? "unavailable_error"
                      : status >= 500 ? "server_error"
                      :                 "invalid_request_error";
    return make_res(status, sd_error(status, message, type));
}

// the message of an error body of sd-server, which is {"error": "text"} or {"error": {"message": "text"}}
std::string sd_error_message(const std::string & body) {
    json j = json::parse_no_throw(body);
    if (j.is_object() && j.contains("error")) {
        const json & e = j.at("error");
        if (e.is_string()) {
            std::string msg = e.get<std::string>();
            if (j.contains("message") && j.at("message").is_string()) {
                msg += ": " + j.at("message").get<std::string>();
            }
            return msg;
        }
        if (e.is_object() && e.contains("message") && e.at("message").is_string()) {
            return e.at("message").get<std::string>();
        }
    }
    return body.empty() ? "empty reply from sd-server" : body.substr(0, 500);
}

// a number that a multipart form delivers as a string
double field_num(const json & body, const char * key, double def) {
    if (!body.contains(key) || body.at(key).is_null()) {
        return def;
    }
    const json & v = body.at(key);
    try {
        if (v.is_number()) {
            return v.get<double>();
        }
        if (v.is_string()) {
            return std::stod(v.get<std::string>());
        }
    } catch (const std::exception &) {
    }
    throw std::invalid_argument(std::string("'") + key + "' must be a number");
}

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int64_t unix_s() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

struct video_job {
    std::string id;        // sd-server job id
    std::string prompt;
    std::string size;
    std::string seconds;
    int64_t     created_at   = 0;  // unix seconds
    int64_t     completed_at = 0;
    int64_t     done_ms      = 0;  // steady clock, when it was seen done
    std::string status       = "queued"; // queued, in_progress, completed, failed
    int         progress     = 0;
    std::string error_code;
    std::string error_message;
    std::string mime_type;
    bool        fetched      = false; // the content was downloaded at least once

    bool is_running() const { return status == "queued" || status == "in_progress"; }
};

class sd_bridge {
public:
    sd_bridge(const common_params & params, server_role & role, std::string alias, std::vector<server_sd_candidate> candidates)
            : params(params), role(role), alias(std::move(alias)), candidates(std::move(candidates)) {
        managed = role.is_managed_by_router();
        server_sd_build_args(params); // throws on a bad --sd-args
        last_activity = now_ms();
    }

    const common_params & params;
    server_role         & role;
    const std::string     alias;
    // the sd-servers to try; a single one is used as it is (no --help probe, no flag filtering)
    const std::vector<server_sd_candidate> candidates;
    bool                  managed = false;

    // the fork that loaded the model, empty until it did
    std::string backend() {
        std::lock_guard<std::mutex> lk(mtx);
        return backend_name;
    }

    // image or video: --sd-type, else what sd-server supports, else the guess made from the model
    std::string media_type() {
        if (!params.sd_type.empty()) {
            return params.sd_type;
        }
        std::lock_guard<std::mutex> lk(mtx);
        const bool img = std::find(supported_modes.begin(), supported_modes.end(), "img_gen") != supported_modes.end();
        const bool vid = std::find(supported_modes.begin(), supported_modes.end(), "vid_gen") != supported_modes.end();
        if (vid != img) {
            return vid ? "video" : "image";
        }
        return server_sd_guess_type(params);
    }

    //
    // lifecycle
    //

    // start sd-server if it is not running and wait until it answers; returns its port
    // `lease` counts the caller as an active request, see release()
    int acquire(bool lease) {
        std::unique_lock<std::mutex> lk(mtx);
        while (true) {
            if (stopping) {
                throw std::runtime_error("server is shutting down");
            }
            if (state == state_t::RUNNING) {
                if (lease) {
                    n_active++;
                }
                last_activity = now_ms();
                return port;
            }
            if (state == state_t::STARTING || state == state_t::STOPPING) {
                cv.wait(lk);
                continue;
            }
            // STOPPED: this thread starts it, the others wait
            state = state_t::STARTING;
            lk.unlock();
            const bool wakeup = started_once;
            if (wakeup) {
                notify("loading", json::object());
            }
            std::shared_ptr<sd_proc> p;
            int new_port = 0;
            std::string error;
            try {
                p = start(new_port);
            } catch (const std::exception & e) {
                error = e.what();
                p.reset();
            }
            lk.lock();
            if (!p) {
                state = state_t::STOPPED;
                cv.notify_all();
                lk.unlock();
                if (wakeup) {
                    notify("sleeping", json::object());
                }
                throw std::runtime_error(error);
            }
            proc          = std::move(p);
            port          = new_port;
            state         = state_t::RUNNING;
            started_once  = true;
            last_activity = now_ms();
            cv.notify_all();
            lk.unlock();
            if (wakeup) {
                notify("ready", json::object());
            }
            lk.lock();
        }
    }

    void release() {
        std::lock_guard<std::mutex> lk(mtx);
        if (n_active > 0) {
            n_active--;
        }
        last_activity = now_ms();
    }

    bool is_sleeping() {
        std::lock_guard<std::mutex> lk(mtx);
        return state == state_t::STOPPED && started_once;
    }

    // the router asked to exit, or a signal: the grandchild must not outlive us
    void shutdown() {
        std::shared_ptr<sd_proc> p;
        {
            std::lock_guard<std::mutex> lk(mtx);
            stopping = true;
            p = proc;
            cv.notify_all();
        }
        if (p) {
            p->kill();
        }
    }

    // runs until shutdown(): polls the jobs, reports busy to the router and puts sd-server to sleep when idle
    void run_idle_loop() {
        int64_t last_poll = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mtx);
                if (stopping) {
                    return;
                }
                cv.wait_for(lk, std::chrono::milliseconds(200));
                if (stopping) {
                    return;
                }
            }
            const int64_t t = now_ms();
            if (t - last_poll < 1000) {
                continue;
            }
            last_poll = t;
            tick();
        }
    }

    //
    // video jobs
    //

    json video_json(const video_job & j) const {
        json err = nullptr;
        if (j.status == "failed") {
            err = {{"code", j.error_code.empty() ? "generation_failed" : j.error_code}, {"message", j.error_message}};
        }
        return {
            {"id",           server_sd_make_video_id(alias, j.id)},
            {"object",       "video"},
            {"model",        alias},
            {"status",       j.status},
            {"progress",     j.progress},
            {"created_at",   j.created_at},
            {"completed_at", j.completed_at > 0 ? json(j.completed_at) : json(nullptr)},
            {"expires_at",   nullptr},
            {"size",         j.size},
            {"seconds",      j.seconds},
            {"prompt",       j.prompt},
            {"error",        err},
        };
    }

    void add_job(video_job && j) {
        {
            std::lock_guard<std::mutex> lk(mtx);
            jobs[j.id] = std::move(j);
        }
        report_busy();
    }

    // false when the job is unknown
    bool get_job(const std::string & id, video_job & out) {
        std::lock_guard<std::mutex> lk(mtx);
        auto it = jobs.find(id);
        if (it == jobs.end()) {
            return false;
        }
        out = it->second;
        return true;
    }

    std::vector<video_job> list_jobs() {
        std::lock_guard<std::mutex> lk(mtx);
        std::vector<video_job> out;
        for (const auto & [id, j] : jobs) {
            out.push_back(j);
        }
        std::sort(out.begin(), out.end(), [](const video_job & a, const video_job & b) {
            return a.created_at > b.created_at;
        });
        return out;
    }

    void erase_job(const std::string & id) {
        {
            std::lock_guard<std::mutex> lk(mtx);
            jobs.erase(id);
        }
        report_busy();
    }

    void mark_fetched(const std::string & id) {
        std::lock_guard<std::mutex> lk(mtx);
        auto it = jobs.find(id);
        if (it != jobs.end()) {
            it->second.fetched = true;
        }
    }

    // ask sd-server for the state of a job that is not done; it does not wake a sleeping sd-server
    void refresh_job(const std::string & id) {
        int p = 0;
        {
            std::lock_guard<std::mutex> lk(mtx);
            auto it = jobs.find(id);
            if (it == jobs.end() || !it->second.is_running() || state != state_t::RUNNING) {
                return;
            }
            p = port;
        }
        const sd_reply r = sd_call(p, "GET", "/sdcpp/v1/jobs/" + id);
        std::lock_guard<std::mutex> lk(mtx);
        auto it = jobs.find(id);
        if (it == jobs.end()) {
            return;
        }
        video_job & j = it->second;
        if (r.status == 404 || r.status == 410) {
            fail_job(j, "job_expired", "sd-server no longer knows this job");
            return;
        }
        if (r.status != 200) {
            return; // transient: sd-server busy or restarting, the next poll will tell
        }
        const json st = json::parse_no_throw(r.body);
        if (!st.is_object()) {
            return;
        }
        const std::string s = json_value(st, "status", std::string());
        if (s == "queued") {
            j.status = "queued";
        } else if (s == "generating") {
            j.status = "in_progress";
            const json pr = json_value(st, "progress", json::object());
            const double total = pr.is_object() && pr.contains("total") && pr.at("total").is_number() ? pr.at("total").get<double>() : 0.0;
            const double done  = pr.is_object() && pr.contains("completed") && pr.at("completed").is_number() ? pr.at("completed").get<double>() : 0.0;
            if (total > 0) {
                j.progress = std::max(j.progress, std::min(99, (int) std::floor(100.0 * done / total)));
            }
        } else if (s == "completed") {
            j.status       = "completed";
            j.progress     = 100;
            j.completed_at = unix_s();
            j.done_ms      = now_ms();
            const json res = json_value(st, "result", json::object());
            j.mime_type    = res.is_object() ? json_value(res, "mime_type", std::string()) : std::string();
        } else if (s == "failed" || s == "cancelled") {
            const json e = json_value(st, "error", json::object());
            fail_job(j,
                e.is_object() ? json_value(e, "code", std::string("generation_failed")) : std::string("generation_failed"),
                e.is_object() ? json_value(e, "message", std::string()) : std::string());
        }
    }

    // the formats sd-server can encode a video as, in the order of preference of this bridge
    std::string pick_video_format(const std::string & wanted) {
        std::lock_guard<std::mutex> lk(mtx);
        auto has = [&](const std::string & f) {
            return std::find(vid_formats.begin(), vid_formats.end(), f) != vid_formats.end();
        };
        if (!wanted.empty()) {
            if (!vid_formats.empty() && !has(wanted)) {
                std::string list;
                for (const auto & f : vid_formats) {
                    list += (list.empty() ? "" : ", ") + f;
                }
                throw std::invalid_argument("output_format '" + wanted + "' is not available, expected one of: " + list);
            }
            return wanted;
        }
        if (has("mp4")) {
            return "mp4";
        }
        if (has("webm")) {
            return "webm";
        }
        return vid_formats.empty() ? "" : vid_formats.front();
    }

private:
    enum class state_t { STOPPED, STARTING, RUNNING, STOPPING };

    std::mutex              mtx;
    std::condition_variable cv;
    state_t                 state        = state_t::STOPPED;
    bool                    stopping     = false;
    bool                    started_once = false;
    std::shared_ptr<sd_proc> proc;
    int                     port         = 0;
    int                     n_active     = 0;
    int64_t                 last_activity = 0;
    std::map<std::string, video_job> jobs;
    std::vector<std::string> vid_formats;
    std::vector<std::string> supported_modes; // img_gen / vid_gen, from the capabilities of sd-server
    bool                    busy_reported = false;
    int                     chosen = -1;     // index of the candidate that loaded the model
    std::string             backend_name;
    std::map<std::string, std::set<std::string>> help_cache; // by executable; only the thread that starts touches it

    void notify(const std::string & st, const json & payload) {
        if (managed) {
            role.notify_to_router(st, payload);
        }
    }

    static void fail_job(video_job & j, const std::string & code, const std::string & message) {
        j.status        = "failed";
        j.error_code    = code;
        j.error_message = message;
        j.completed_at  = unix_s();
        j.done_ms       = now_ms();
    }

    // true while a job needs sd-server: running, or done but not downloaded yet
    // call with mtx held
    bool needs_sd_locked() const {
        const int64_t t = now_ms();
        for (const auto & [id, j] : jobs) {
            if (j.is_running()) {
                return true;
            }
            if (j.status == "completed" && !j.fetched && t - j.done_ms < SD_RETAIN_DONE_MS) {
                return true;
            }
        }
        return false;
    }

    // tell the router while a job runs outside of any request, so the model is not evicted for another one
    void report_busy() {
        bool busy = false;
        {
            std::lock_guard<std::mutex> lk(mtx);
            for (const auto & [id, j] : jobs) {
                if (j.is_running()) {
                    busy = true;
                    break;
                }
            }
            if (busy == busy_reported) {
                return;
            }
            busy_reported = busy;
        }
        notify("busy", {{"busy", busy}});
    }

    // sd-server did not come up: it exited (the model family is unknown to it, ...) or could not run at all
    struct start_failure : std::runtime_error {
        using std::runtime_error::runtime_error;
    };

    // the flags an sd-server lists in its --help, probed once per bridge; empty when it did not answer
    const std::set<std::string> & help_flags(const server_sd_candidate & c) {
        auto it = help_cache.find(c.exe);
        if (it != help_cache.end()) {
            return it->second;
        }
        std::set<std::string> flags;
        sd_proc p;
        if (p.sp.sproc.create({ c.exe, "--help" }, subprocess_option_no_window | subprocess_option_inherit_environment)) {
            std::string text;
            char chunk[4096];
            const int64_t deadline = now_ms() + 10000;
            while (now_ms() < deadline) {
                bool any = false;
                for (int i = 0; i < SERVER_SUBPROC_STREAMS; i++) {
                    int n;
                    while ((n = p.sp.read_output((server_subproc_stream) i, chunk, sizeof(chunk))) > 0) {
                        text.append(chunk, (size_t) n);
                        any = true;
                    }
                }
                if (p.sp.output_closed()) {
                    break;
                }
                if (!any) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
            }
            // "  -m, --model <string>  ...": the flags open the line
            size_t pos = 0;
            while (pos < text.size()) {
                size_t nl = text.find('\n', pos);
                if (nl == std::string::npos) {
                    nl = text.size();
                }
                size_t i = pos;
                while (i < nl && (text[i] == ' ' || text[i] == '\t')) {
                    i++;
                }
                while (i < nl && text[i] == '-') {
                    size_t j = i;
                    while (j < nl && text[j] != ' ' && text[j] != ',' && text[j] != '\t' && text[j] != '\r') {
                        j++;
                    }
                    flags.insert(text.substr(i, j - i));
                    while (j < nl && (text[j] == ',' || text[j] == ' ')) {
                        j++;
                    }
                    i = j;
                }
                pos = nl + 1;
            }
        }
        if (flags.empty()) {
            SRV_WRN("could not read the options of %s, none are filtered\n", c.exe.c_str());
        }
        return help_cache.emplace(c.exe, std::move(flags)).first->second;
    }

    // start the sd-server that serves the model: the fork that loaded it before, else the candidates in order until
    // one gets ready. Only one thread starts at a time (state STARTING).
    std::shared_ptr<sd_proc> start(int & out_port) {
        if (candidates.empty()) {
            throw std::runtime_error("sd-server executable not found, use --sd-server or put it next to llama-server");
        }
        std::vector<size_t> order;
        if (chosen >= 0) {
            order.push_back((size_t) chosen);
        } else {
            for (size_t i = 0; i < candidates.size(); i++) {
                order.push_back(i);
            }
        }
        std::string errors;
        for (size_t i = 0; i < order.size(); i++) {
            const server_sd_candidate & c = candidates[order[i]];
            try {
                auto p = spawn(c, out_port);
                try {
                    wait_ready(*p, out_port);
                } catch (...) {
                    p->kill();
                    throw;
                }
                fetch_capabilities(out_port);
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    chosen       = (int) order[i];
                    backend_name = c.name;
                }
                SRV_INF("model name=%s is served by %s (%s)\n", alias.c_str(), c.name.c_str(), c.exe.c_str());
                return p;
            } catch (const start_failure & e) {
                if (order.size() == 1) {
                    throw std::runtime_error(e.what());
                }
                SRV_WRN("%s failed to load model name=%s: %s\n", c.name.c_str(), alias.c_str(), e.what());
                std::string why = e.what();
                while (!why.empty() && (why.back() == '\n' || why.back() == '\r')) {
                    why.pop_back();
                }
                errors += "\n- " + c.name + " (" + c.exe + "): " + why;
            }
        }
        throw std::runtime_error("none of the stable-diffusion.cpp servers could load the model:" + errors);
    }

    std::shared_ptr<sd_proc> spawn(const server_sd_candidate & c, int & out_port) {
        out_port = common_http_get_free_port();
        if (out_port <= 0) {
            throw std::runtime_error("failed to get a port number for sd-server");
        }
        // a single sd-server (--sd-server) is not second-guessed
        std::vector<std::string> sd_args;
        if (candidates.size() > 1 || c.name != "custom") {
            const std::set<std::string> & flags = help_flags(c);
            std::vector<std::string> dropped;
            sd_args = server_sd_build_args(params, flags.empty() ? nullptr : &flags, &dropped);
            for (const auto & f : dropped) {
                SRV_WRN("option %s not supported by %s, ignored\n", f.c_str(), fs::path(c.exe).filename().string().c_str());
            }
        } else {
            sd_args = server_sd_build_args(params);
        }
        std::vector<std::string> args = { c.exe, "--listen-ip", "127.0.0.1", "--listen-port", std::to_string(out_port) };
        args.insert(args.end(), sd_args.begin(), sd_args.end());

        SRV_INF("spawning %s for model name=%s on port %d\n", fs::path(c.exe).filename().string().c_str(), alias.c_str(), out_port);
        for (const auto & a : args) {
            SRV_INF("  %s\n", a.c_str());
        }
        auto p = std::make_shared<sd_proc>();
        if (!p->sp.sproc.create(args, subprocess_option_no_window | subprocess_option_inherit_environment)) {
            throw start_failure("failed to spawn sd-server: " + c.exe);
        }
        p->start_log_thread();
        return p;
    }

    // sd-server listens after it probed the model files; its model components load on the first job
    void wait_ready(sd_proc & p, int sd_port) {
        const int64_t deadline = now_ms() + (int64_t) SD_START_TIMEOUT_S * 1000;
        while (true) {
            {
                std::lock_guard<std::mutex> lk(mtx);
                if (stopping) {
                    throw std::runtime_error("server is shutting down");
                }
            }
            if (!p.sp.is_alive()) {
                // let the log thread read the last words
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                throw start_failure("sd-server exited while starting:\n" + p.tail_str());
            }
            if (sd_call(sd_port, "GET", "/sdcpp/v1/capabilities", "", 2).status == 200) {
                return;
            }
            if (now_ms() > deadline) {
                throw std::runtime_error("timeout waiting for sd-server to start");
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
        }
    }

    void fetch_capabilities(int sd_port) {
        std::vector<std::string> formats;
        std::vector<std::string> modes;
        const sd_reply r = sd_call(sd_port, "GET", "/sdcpp/v1/capabilities", "", 10);
        const json caps = json::parse_no_throw(r.body);
        if (caps.is_object()) {
            auto read = [&](const json & arr) {
                if (arr.is_array()) {
                    for (const auto & f : arr) {
                        if (f.is_string()) {
                            formats.push_back(f.get<std::string>());
                        }
                    }
                }
            };
            if (caps.contains("supported_modes") && caps.at("supported_modes").is_array()) {
                for (const auto & m : caps.at("supported_modes")) {
                    if (m.is_string()) {
                        modes.push_back(m.get<std::string>());
                    }
                }
            }
            if (caps.contains("output_formats_by_mode") && caps.at("output_formats_by_mode").is_object()) {
                read(json_value(caps.at("output_formats_by_mode"), "vid_gen", json::array()));
            }
        }
        std::lock_guard<std::mutex> lk(mtx);
        vid_formats = std::move(formats);
        supported_modes = std::move(modes);
    }

    void tick() {
        // the jobs first: what is done is what the idle check looks at
        std::vector<std::string> running;
        {
            std::lock_guard<std::mutex> lk(mtx);
            for (const auto & [id, j] : jobs) {
                if (j.is_running()) {
                    running.push_back(id);
                }
            }
        }
        for (const auto & id : running) {
            refresh_job(id);
        }
        report_busy();

        // sd-server died on its own
        std::shared_ptr<sd_proc> dead;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (state == state_t::RUNNING && proc && !proc->sp.is_alive()) {
                SRV_ERR("sd-server of model name=%s exited unexpectedly:\n%s\n", alias.c_str(), proc->tail_str().c_str());
                state = state_t::STOPPING;
                dead  = std::move(proc);
            }
        }
        if (dead) {
            dead->kill();
            std::lock_guard<std::mutex> lk(mtx);
            for (auto & [id, j] : jobs) {
                if (j.is_running()) {
                    fail_job(j, "sd_server_exited", "sd-server exited unexpectedly");
                }
            }
            state = state_t::STOPPED;
            cv.notify_all();
            // the next request starts it again
        }
        if (dead) {
            report_busy();
            notify("sleeping", json::object());
            return;
        }

        // idle: free the VRAM
        if (params.sleep_idle_seconds <= 0) {
            return;
        }
        std::shared_ptr<sd_proc> victim;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (state != state_t::RUNNING || n_active > 0 || needs_sd_locked()) {
                return;
            }
            if (now_ms() - last_activity < (int64_t) params.sleep_idle_seconds * 1000) {
                return;
            }
            state  = state_t::STOPPING;
            victim = std::move(proc);
            jobs.clear(); // the finished ones were downloaded or expired
        }
        SRV_INF("model name=%s idle for %d seconds, stopping sd-server\n", alias.c_str(), params.sleep_idle_seconds);
        victim->kill();
        victim.reset();
        {
            std::lock_guard<std::mutex> lk(mtx);
            state = state_t::STOPPED;
            cv.notify_all();
        }
        notify("sleeping", json::object());
    }
};

// counts a request in flight, so that the bridge does not sleep under it
struct lease_guard {
    sd_bridge & b;
    int         port;
    bool        held = true;
    explicit lease_guard(sd_bridge & b) : b(b), port(b.acquire(true)) {}
    ~lease_guard() { if (held) b.release(); }
    // hand the lease over, to the proxy that keeps it until its response is sent
    void detach() { held = false; }
};

// forward a request to sd-server as it is, the proxy keeps the lease until the response is done
server_http_res_ptr forward_to_sd(sd_bridge & b, const server_http_req & req, const std::string & path, const std::string & body, int32_t timeout_s,
                                  const std::vector<std::pair<std::string, uploaded_file>> & files) {
    lease_guard lease(b);
    std::map<std::string, std::string> headers = {{"Content-Type", "application/json"}};
    auto proxy = std::make_unique<server_http_proxy>(
        "POST", "http", "127.0.0.1", lease.port, path, headers, body, files,
        req.should_stop, timeout_s, timeout_s);
    proxy->cleanup = [&b]() { b.release(); };
    lease.detach();
    return proxy;
}

// the fields of a form request arrive as strings; structured ones are JSON in a string
json parse_json_field(const json & v) {
    if (v.is_string()) {
        json j = json::parse_no_throw(v.get<std::string>());
        if (!j.is_discarded()) {
            return j;
        }
        throw std::invalid_argument("'extra_body' is not valid JSON");
    }
    return v;
}

// POST /v1/images/generations and /v1/images/edits
server_http_res_ptr handle_images(sd_bridge & b, const server_http_req & req, const std::string & path) {
    json body = json::parse(req.body);
    if (!body.is_object()) {
        throw std::invalid_argument("the body must be a JSON object or a multipart form");
    }
    const std::string fmt = json_value(body, "response_format", std::string("b64_json"));
    if (fmt != "b64_json") {
        // sd-server has no file store to link to
        return make_err(400, "response_format '" + fmt + "' is not supported, images are returned as b64_json");
    }
    body.erase("response_format");

    // every uploaded part is forwarded in order (several image[] are several reference images)
    std::vector<std::pair<std::string, uploaded_file>> files = req.files_all;
    if (files.empty() && path == "/v1/images/edits") {
        // the JSON form of an edit: images: [{image_url}] and mask: {image_url} become the multipart form sd-server reads
        auto data_of = [](const json & v, const char * what) {
            std::string url;
            if (v.is_string()) {
                url = v.get<std::string>();
            } else if (v.is_object() && v.contains("image_url") && v.at("image_url").is_string()) {
                url = v.at("image_url").get<std::string>();
            } else if (v.is_object() && v.contains("image_url") && v.at("image_url").is_object() && v.at("image_url").contains("url")) {
                url = json_value(v.at("image_url"), "url", std::string());
            }
            if (url.compare(0, 5, "data:") == 0) {
                const size_t comma = url.find(',');
                if (comma == std::string::npos) {
                    url.clear();
                } else {
                    url = url.substr(comma + 1);
                }
            } else if (url.compare(0, 4, "http") == 0) {
                url.clear(); // sd-server has no way to fetch it, and neither does this bridge
            }
            if (url.empty()) {
                throw std::invalid_argument(std::string("'") + what + "' must be a base64 or data URL image");
            }
            const std::string raw = base64::decode(url);
            return uploaded_file{ raw_buffer(raw.begin(), raw.end()), "image.png", "image/png" };
        };
        for (const char * key : { "images", "image" }) {
            if (!body.contains(key)) {
                continue;
            }
            const json arr = body.at(key).is_array() ? body.at(key) : json::array({ body.at(key) });
            for (const auto & item : arr) {
                files.emplace_back("image[]", data_of(item, key));
            }
            body.erase(key);
        }
        if (body.contains("mask")) {
            files.emplace_back("mask", data_of(body.at("mask"), "mask"));
            body.erase("mask");
        }
        if (!files.empty()) {
            // the proxy writes the other fields as form fields, which are strings
            std::vector<std::string> keys;
            for (const auto & [k, v] : body.items()) {
                if (!v.is_string()) {
                    keys.push_back(k);
                }
            }
            for (const auto & k : keys) {
                body[k] = body.at(k).dump();
            }
        }
    }

    // sd-server takes its native options in a tag of the prompt
    if (body.contains("extra_body")) {
        const json extra = parse_json_field(body.at("extra_body"));
        body.erase("extra_body");
        if (!extra.is_object()) {
            throw std::invalid_argument("'extra_body' must be an object");
        }
        body["prompt"] = json_value(body, "prompt", std::string()) + "<sd_cpp_extra_args>" + extra.dump() + "</sd_cpp_extra_args>";
    }
    return forward_to_sd(b, req, path, body.dump(), b.params.timeout_read, files);
}

// POST /v1/videos: the OpenAI video object on top of the async vid_gen of sd-server
server_http_res_ptr handle_video_create(sd_bridge & b, const server_http_req & req) {
    json body = json::parse(req.body);
    if (!body.is_object()) {
        throw std::invalid_argument("the body must be a JSON object or a multipart form");
    }
    const std::string prompt = json_value(body, "prompt", std::string());
    if (prompt.empty()) {
        throw std::invalid_argument("'prompt' is required");
    }

    double seconds = field_num(body, "seconds", 4);
    if (seconds <= 0 || seconds > 600) {
        throw std::invalid_argument("'seconds' must be between 0 and 600");
    }
    int width = 832, height = 480;
    std::string size = "832x480";
    if (body.contains("size") && body.at("size").is_string() && !body.at("size").get<std::string>().empty()) {
        size = body.at("size").get<std::string>();
        if (sscanf(size.c_str(), "%dx%d", &width, &height) != 2 || width <= 0 || height <= 0) {
            throw std::invalid_argument("'size' must look like 832x480");
        }
    } else if (body.contains("width") || body.contains("height")) {
        width  = (int) field_num(body, "width",  width);
        height = (int) field_num(body, "height", height);
        size   = std::to_string(width) + "x" + std::to_string(height);
    }
    const int fps = (int) field_num(body, "fps", 16);
    if (fps <= 0) {
        throw std::invalid_argument("'fps' must be positive");
    }
    // the core of sd-server aligns the count to what the model needs (4n+1 for Wan)
    int frames = (int) std::lround(seconds * fps);
    if (body.contains("frames") || body.contains("video_frames")) {
        frames = (int) field_num(body, body.contains("frames") ? "frames" : "video_frames", frames);
    }
    frames = std::max(frames, 1);

    json native = {
        {"prompt",       prompt},
        {"width",        width},
        {"height",       height},
        {"video_frames", frames},
        {"fps",          fps},
    };
    if (body.contains("negative_prompt")) {
        native["negative_prompt"] = json_value(body, "negative_prompt", std::string());
    }
    if (body.contains("seed")) {
        native["seed"] = (int64_t) field_num(body, "seed", -1);
    }
    json sample = json::object();
    if (body.contains("steps") || body.contains("sample_steps")) {
        sample["sample_steps"] = (int) field_num(body, body.contains("steps") ? "steps" : "sample_steps", 20);
    }
    if (body.contains("cfg_scale")) {
        sample["guidance"] = {{"txt_cfg", field_num(body, "cfg_scale", 7.0)}};
    }
    if (body.contains("flow_shift")) {
        sample["flow_shift"] = field_num(body, "flow_shift", 0.0);
    }
    if (!sample.empty()) {
        native["sample_params"] = sample;
    }

    // the reference image of an image to video request: an uploaded file, a data URL or base64
    auto it = req.files.find("input_reference");
    if (it != req.files.end() && !it->second.data.empty()) {
        native["init_image"] = base64::encode(reinterpret_cast<const char *>(it->second.data.data()), it->second.data.size());
    } else if (body.contains("input_reference")) {
        const json & ref = body.at("input_reference");
        if (ref.is_string()) {
            native["init_image"] = ref;
        } else if (ref.is_object() && ref.contains("image_url") && ref.at("image_url").is_string()) {
            native["init_image"] = ref.at("image_url");
        } else {
            throw std::invalid_argument("'input_reference' must be an uploaded file or a base64 / data URL image");
        }
    }

    // anything else of sd-server, merged on top
    if (body.contains("extra_body")) {
        const json extra = parse_json_field(body.at("extra_body"));
        if (!extra.is_object()) {
            throw std::invalid_argument("'extra_body' must be an object");
        }
        for (const auto & [k, v] : extra.items()) {
            native[k] = v;
        }
    }

    lease_guard lease(b); // starts sd-server if it sleeps; capabilities are known from here on
    const std::string out_fmt = b.pick_video_format(json_value(body, "output_format", std::string()));
    if (!out_fmt.empty()) {
        native["output_format"] = out_fmt;
    }

    const sd_reply r = sd_call(lease.port, "POST", "/sdcpp/v1/vid_gen", native.dump(), 300);
    if (r.status == 0) {
        return make_err(502, "sd-server did not answer: " + r.error);
    }
    if (r.status != 202 && r.status != 200) {
        return make_err(r.status >= 400 && r.status < 600 ? r.status : 502, sd_error_message(r.body));
    }
    const json sub = json::parse_no_throw(r.body);
    const std::string job_id = sub.is_object() ? json_value(sub, "id", std::string()) : std::string();
    if (job_id.empty()) {
        return make_err(502, "sd-server returned no job id");
    }

    char secs[32];
    snprintf(secs, sizeof(secs), "%g", seconds);
    video_job j;
    j.id         = job_id;
    j.prompt     = prompt;
    j.size       = size;
    j.seconds    = secs;
    j.created_at = unix_s();
    const json created = b.video_json(j);
    b.add_job(std::move(j));
    return make_res(200, created);
}

// the video id of the request, resolved to the sd-server job; returns false with `res` set when it is not ours
bool resolve_video(sd_bridge & b, const server_http_req & req, std::string & job_id, server_http_res_ptr & res) {
    std::string model;
    const std::string id = req.get_param("id");
    if (!parse_video_id(id, model, job_id)) {
        res = make_err(404, "video '" + id + "' not found");
        return false;
    }
    video_job j;
    if (!b.get_job(job_id, j)) {
        res = make_err(404, "video '" + id + "' not found (expired, deleted, or the model went to sleep)");
        return false;
    }
    return true;
}

server_http_res_ptr handle_video_get(sd_bridge & b, const server_http_req & req) {
    std::string job_id;
    server_http_res_ptr err;
    if (!resolve_video(b, req, job_id, err)) {
        return err;
    }
    b.refresh_job(job_id);
    video_job j;
    if (!b.get_job(job_id, j)) {
        return make_err(404, "video not found");
    }
    return make_res(200, b.video_json(j));
}

server_http_res_ptr handle_video_list(sd_bridge & b, const server_http_req &) {
    json data = json::array();
    for (const auto & j : b.list_jobs()) {
        b.refresh_job(j.id);
    }
    for (const auto & j : b.list_jobs()) {
        data.push_back(b.video_json(j));
    }
    json out = {
        {"object",   "list"},
        {"data",     data},
        {"has_more", false},
    };
    if (!data.empty()) {
        out["first_id"] = data.front().at("id");
        out["last_id"]  = data.back().at("id");
    }
    return make_res(200, out);
}

server_http_res_ptr handle_video_content(sd_bridge & b, const server_http_req & req) {
    std::string job_id;
    server_http_res_ptr err;
    if (!resolve_video(b, req, job_id, err)) {
        return err;
    }
    b.refresh_job(job_id);
    video_job j;
    if (!b.get_job(job_id, j)) {
        return make_err(404, "video not found");
    }
    if (j.status == "failed") {
        return make_err(409, "video generation failed: " + j.error_message);
    }
    if (j.status != "completed") {
        return make_err(409, "video is not ready yet (status: " + j.status + ")");
    }

    lease_guard lease(b);
    auto res = std::make_unique<server_http_res>();
    // unsloth's sd-server serves the raw file, which spares a base64 copy of it
    sd_reply media = sd_call(lease.port, "GET", "/sdcpp/v1/jobs/" + job_id + "/media", "", 600);
    if (media.status == 200) {
        res->content_type = media.content_type.empty() ? (j.mime_type.empty() ? "application/octet-stream" : j.mime_type) : media.content_type;
        res->data         = std::move(media.body);
        b.mark_fetched(job_id);
        return res;
    }
    const sd_reply r = sd_call(lease.port, "GET", "/sdcpp/v1/jobs/" + job_id, "", 600);
    if (r.status != 200) {
        return make_err(r.status == 404 || r.status == 410 ? 404 : 502, "cannot read the video from sd-server: " + sd_error_message(r.body));
    }
    const json st = json::parse_no_throw(r.body);
    const json result = st.is_object() ? json_value(st, "result", json::object()) : json::object();
    const std::string b64 = result.is_object() ? json_value(result, "b64_json", std::string()) : std::string();
    if (b64.empty()) {
        return make_err(502, "sd-server returned no video data");
    }
    res->data         = base64::decode(b64);
    res->content_type = json_value(result, "mime_type", std::string("application/octet-stream"));
    b.mark_fetched(job_id);
    return res;
}

server_http_res_ptr handle_video_delete(sd_bridge & b, const server_http_req & req) {
    std::string job_id;
    server_http_res_ptr err;
    if (!resolve_video(b, req, job_id, err)) {
        return err;
    }
    {
        lease_guard lease(b);
        // cancelling a job that is done is harmless, sd-server answers with its state
        sd_call(lease.port, "POST", "/sdcpp/v1/jobs/" + job_id + "/cancel", "", 60);
    }
    b.erase_job(job_id);
    return make_res(200, {
        {"id",      req.get_param("id")},
        {"object",  "video.deleted"},
        {"deleted", true},
    });
}

} // namespace

//
// the child process
//

int server_run_sd(
        common_params & params,
        server_role & role,
        const std::function<server_http_context::handler_t(server_http_context::handler_t)> & wrap,
        const std::function<void(std::function<void(int)>)> & set_shutdown_handler) {
    if (!server_sd_enabled(params)) {
        SRV_ERR("%s", "the model has no stable-diffusion.cpp option (sd-args, sd-model, vae, clip_l, ...) and no diffusion model file\n");
        return 1;
    }
    std::vector<server_sd_candidate> candidates = server_sd_find_servers(params);
    if (candidates.empty()) {
        SRV_ERR("%s", "sd-server executable not found, use --sd-server or put it next to llama-server\n");
        return 1;
    }
    const std::string alias = server_get_model_name(params);
    // the guess until sd-server reports what it supports
    std::string sd_type = server_sd_guess_type(params);
    json architecture = server_sd_architecture(sd_type);
    std::mutex arch_mtx;
    const auto get_arch = [&]() {
        std::lock_guard<std::mutex> lk(arch_mtx);
        return architecture;
    };

    std::unique_ptr<sd_bridge> bridge;
    try {
        bridge = std::make_unique<sd_bridge>(params, role, alias, std::move(candidates));
    } catch (const std::exception & e) {
        SRV_ERR("invalid sd options: %s\n", e.what());
        return 1;
    }

    server_http_context ctx_http;
    if (!ctx_http.init(params)) {
        SRV_ERR("%s", "failed to initialize HTTP server\n");
        return 1;
    }

    sd_bridge & b = *bridge;

    // the router's exit command and EOF on stdin end the process with exit(), which skips the stack
    static std::atomic<sd_bridge *> exit_bridge{nullptr};
    exit_bridge.store(&b);
    std::atexit([]() {
        if (sd_bridge * p = exit_bridge.load()) {
            p->shutdown();
        }
    });

    ctx_http.get("/health", wrap([](const server_http_req &) {
        return make_res(200, {{"status", "ok"}});
    }));
    ctx_http.get("/v1/health", wrap([](const server_http_req &) {
        return make_res(200, {{"status", "ok"}});
    }));
    ctx_http.get("/props", wrap([&](const server_http_req &) {
        return make_res(200, {
            {"role",         "sd"},
            {"model_alias",  alias},
            {"model_path",   sd_model_path(params)},
            {"modalities",   {{"vision", true}, {"video", false}, {"audio", false}}},
            {"architecture", get_arch()},
            {"is_sleeping",  b.is_sleeping()},
            {"build_info",   std::string(llama_build_info())},
        });
    }));
    const auto get_models = wrap([&](const server_http_req &) {
        return make_res(200, {
            {"object", "list"},
            {"data", json::array({{
                {"id",           alias},
                {"object",       "model"},
                {"owned_by",     "llamacpp"},
                {"created",      unix_s()},
                {"architecture", get_arch()},
            }})},
        });
    });
    ctx_http.get("/v1/models", get_models);
    ctx_http.get("/models",    get_models);

    for (const char * path : { "/v1/images/generations", "/images/generations" }) {
        ctx_http.post(path, wrap([&](const server_http_req & req) {
            return handle_images(b, req, "/v1/images/generations");
        }));
    }
    for (const char * path : { "/v1/images/edits", "/images/edits" }) {
        ctx_http.post(path, wrap([&](const server_http_req & req) {
            return handle_images(b, req, "/v1/images/edits");
        }));
    }
    ctx_http.post("/v1/videos",             wrap([&](const server_http_req & req) { return handle_video_create(b, req);  }));
    ctx_http.get ("/v1/videos",             wrap([&](const server_http_req & req) { return handle_video_list(b, req);    }));
    ctx_http.get ("/v1/videos/:id",         wrap([&](const server_http_req & req) { return handle_video_get(b, req);     }));
    ctx_http.get ("/v1/videos/:id/content", wrap([&](const server_http_req & req) { return handle_video_content(b, req); }));
    ctx_http.del ("/v1/videos/:id",         wrap([&](const server_http_req & req) { return handle_video_delete(b, req);  }));

    std::atomic<bool> shutting_down{false};
    auto shutdown = [&](int) {
        shutting_down.store(true);
        b.shutdown(); // first: an in-flight request fails at once instead of holding the exit
        ctx_http.stop();
    };
    set_shutdown_handler(shutdown);

    if (!ctx_http.start()) {
        SRV_ERR("%s", "exiting due to HTTP server error\n");
        b.shutdown();
        return 1;
    }

    // the router waits for READY, serving /health meanwhile is enough
    std::thread monitor_thread;
    if (role.is_managed_by_router()) {
        monitor_thread = role.setup(shutdown);
        role.notify_to_router(server_state_to_str(SERVER_STATE_LOADING), json::object());
    }

    try {
        b.acquire(false);
    } catch (const std::exception & e) {
        SRV_ERR("failed to start sd-server: %s\n", e.what());
        b.shutdown();
        ctx_http.stop();
        ctx_http.join();
        return 1;
    }
    {
        // sd-server is up: it knows whether the model makes images or videos
        sd_type = b.media_type();
        std::lock_guard<std::mutex> lk(arch_mtx);
        architecture = server_sd_architecture(sd_type);
    }
    ctx_http.is_ready.store(true);

    if (role.is_managed_by_router()) {
        role.notify_to_router(server_state_to_str(SERVER_STATE_READY), {
            {"id",           alias},
            {"object",       "model"},
            {"architecture", get_arch()},
            {"meta",         {{"sd_type", sd_type}, {"sd_backend", b.backend()}}},
        });
    }
    SRV_INF("model name=%s ready (%s generation, %s)\n", alias.c_str(), sd_type.c_str(), b.backend().c_str());

    std::thread idle_thread([&]() { b.run_idle_loop(); });

    ctx_http.join();
    b.shutdown();
    idle_thread.join();
    exit_bridge.store(nullptr);
    if (monitor_thread.joinable()) {
        monitor_thread.join();
    }
    return 0;
}
