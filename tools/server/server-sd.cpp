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
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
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

std::vector<std::string> server_sd_build_args(const common_params & params) {
    std::vector<std::string> args;
    auto add = [&](const std::string & flag, const std::string & value, bool has_value) {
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

std::string server_sd_find_server(const common_params & params) {
    if (!params.sd_server.empty()) {
        return params.sd_server;
    }
#ifdef _WIN32
    static const char * ext = ".exe";
#else
    static const char * ext = "";
#endif
    try {
        const fs::path p = get_server_exec_path().parent_path() / (std::string("sd-server") + ext);
        if (fs::exists(p)) {
            return p.string();
        }
    } catch (const std::exception & e) {
        SRV_WRN("failed to look for sd-server next to llama-server: %s\n", e.what());
    }
    return "";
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

static std::string make_job_id(const char * prefix, const std::string & model, const std::string & job_id) {
    return prefix + hex_encode(model) + "_" + job_id;
}

std::string server_sd_make_video_id(const std::string & model, const std::string & job_id) {
    return make_job_id("video_", model, job_id);
}

// returns the model name and the sd-server job id of an id made with `prefix`
static bool parse_job_id(const std::string & id, const std::string & prefix, std::string & model, std::string & job_id) {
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

static bool parse_video_id(const std::string & id, std::string & model, std::string & job_id) {
    return parse_job_id(id, "video_", model, job_id);
}

static bool parse_image_id(const std::string & id, std::string & model, std::string & job_id) {
    return parse_job_id(id, "img_", model, job_id);
}

std::string server_sd_job_id_model(const std::string & id) {
    std::string model, job_id;
    if (parse_video_id(id, model, job_id) || parse_image_id(id, model, job_id)) {
        return model;
    }
    return "";
}

//
// generated media files
//

std::string server_media_dir(const common_params & params) {
    if (!params.media_dir.empty()) {
        return params.media_dir;
    }
    // the router and its children are the same binary, they agree without being told
    try {
        return (get_server_exec_path().parent_path() / "media").string();
    } catch (const std::exception & e) {
        SRV_WRN("failed to find the folder of llama-server for the media folder: %s\n", e.what());
    }
    return "media";
}

// the extension of a valid media file name "<32 hex digits>.<ext>", empty if the name is not one
static std::string media_name_ext(const std::string & name) {
    static const char * exts[] = { "png", "jpg", "jpeg", "webp", "webm", "avi", "mp4" };
    if (name.size() < 34 || name[32] != '.') {
        return "";
    }
    for (size_t i = 0; i < 32; i++) {
        const char c = name[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            return "";
        }
    }
    const std::string ext = name.substr(33);
    for (const char * e : exts) {
        if (ext == e) {
            return ext;
        }
    }
    return "";
}

// "<32 hex digits>.meta": the record of a stored video next to its file
static bool media_is_meta(const std::string & name) {
    if (name.size() != 37 || name.compare(32, 5, ".meta") != 0) {
        return false;
    }
    for (size_t i = 0; i < 32; i++) {
        const char c = name[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            return false;
        }
    }
    return true;
}

static const char * media_mime(const std::string & ext) {
    if (ext == "png")  return "image/png";
    if (ext == "jpg" || ext == "jpeg") return "image/jpeg";
    if (ext == "webp") return "image/webp";
    if (ext == "webm") return "video/webm";
    if (ext == "avi")  return "video/x-msvideo";
    if (ext == "mp4")  return "video/mp4";
    return "application/octet-stream";
}

// --media-ttl: delete the old files, at most once a minute (a write or a request of a file calls it)
static void media_cleanup(const common_params & params) {
    if (params.media_ttl <= 0) {
        return;
    }
    static std::atomic<int64_t> last{0}; // 0: never
    const int64_t t = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now().time_since_epoch()).count() + 1;
    const int64_t prev = last.load();
    if (prev != 0 && t - prev < 60) {
        return;
    }
    last.store(t);

    std::error_code ec;
    const fs::path dir = server_media_dir(params);
    const auto now = fs::file_time_type::clock::now();
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        if (media_name_ext(it->path().filename().string()).empty() && !media_is_meta(it->path().filename().string())) {
            continue; // not ours
        }
        std::error_code ec2;
        const auto mtime = fs::last_write_time(it->path(), ec2);
        if (!ec2 && now - mtime > std::chrono::seconds(params.media_ttl)) {
            fs::remove(it->path(), ec2);
        }
    }
}

// store the bytes under a random 128-bit name; returns the name of the file
static std::string media_save(const common_params & params, const std::string & data, const std::string & ext) {
    media_cleanup(params);
    std::random_device rd;
    char name[48];
    const unsigned r0 = (unsigned) rd(), r1 = (unsigned) rd(), r2 = (unsigned) rd(), r3 = (unsigned) rd();
    snprintf(name, sizeof(name), "%08x%08x%08x%08x.", r0, r1, r2, r3);
    const std::string file = std::string(name) + ext;
    fs_write_atomic(fs::path(server_media_dir(params)) / file, data); // creates the folder, writes a temp file and renames it
    return file;
}

//
// finished videos are written to the media folder as soon as they are done, so they outlive the sd-server
// (sleep, eviction, restart). The name is made from the video id: any process finds it again.
//

// 128 bits as 32 hex digits, from two FNV-1a style hashes of the video id
static std::string video_stem(const std::string & video_id) {
    uint64_t h1 = 1469598103934665603ULL;
    uint64_t h2 = 0x9e3779b97f4a7c15ULL;
    for (unsigned char c : video_id) {
        h1 = (h1 ^ c) * 1099511628211ULL;
        h2 = (h2 + c + 0x7f4a7c15ULL) * 0x100000001b3ULL;
        h2 ^= h2 >> 29;
    }
    char buf[40];
    snprintf(buf, sizeof(buf), "%016llx%016llx", (unsigned long long) h1, (unsigned long long) h2);
    return buf;
}

static std::string video_ext_from_mime(const std::string & mime) {
    if (mime.find("webm") != std::string::npos) return "webm";
    if (mime.find("mp4")  != std::string::npos) return "mp4";
    if (mime.find("avi")  != std::string::npos) return "avi";
    return "webm";
}

// the record of a stored video: its object (as returned by GET /v1/videos/{id}) and the file name
static bool video_stored_lookup(const common_params & params, const std::string & video_id, json & obj, fs::path & file) {
    const std::string stem = video_stem(video_id);
    const fs::path meta = fs::path(server_media_dir(params)) / (stem + ".meta");
    std::error_code ec;
    if (!fs::is_regular_file(meta, ec)) {
        return false;
    }
    std::ifstream f(meta, std::ios::binary);
    const json m = json::parse_no_throw(std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()));
    if (!m.is_object() || !m.contains("video") || !m.contains("file")) {
        return false;
    }
    const std::string name = m.at("file").get<std::string>();
    if (media_name_ext(name).empty()) {
        return false;
    }
    file = fs::path(server_media_dir(params)) / name;
    if (!fs::is_regular_file(file, ec)) {
        fs::remove(meta, ec); // the file expired or was deleted
        return false;
    }
    obj = m.at("video");
    return true;
}

static void video_stored_delete(const common_params & params, const std::string & video_id, const fs::path & file) {
    std::error_code ec;
    fs::remove(file, ec);
    fs::remove(fs::path(server_media_dir(params)) / (video_stem(video_id) + ".meta"), ec);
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

// the sigmas of the CLI presets of sd-cli (--sigmas NAME), which the native JSON has no name for
const char * sigmas_preset(const std::string & name) {
    static const std::map<std::string, const char *> presets = {
        {"qwen-image-2.1-turbo", "1.0,0.978453,0.95418,0.926626,0.89508,0.845148,0.704534,0.414568,0.0"},
        {"p-h3-image",           "1.0,0.984753,0.967905,0.951688,0.925372,0.881923,0.810083,0.528718,0.0"},
        {"minimax-h3-image",     "1.0,0.9675236940383911,0.8875485062599182,0.75,0.5327739119529724,0.23200887441635132,0.0"},
        {"hyperflow-h3-flash-4", "1.0,0.962575853,0.755781889,0.312497854,0.0"},
        {"hyperflow-h3-flash-6", "1.0,0.982655942,0.914642572,0.674755692,0.385223746,0.159055337,0.0"},
        {"hyperflow-h3-flash-8", "1.0,0.993909776,0.9842875,0.966063678,0.923076928,0.834942341,0.696852028,0.468753338,0.0"},
    };
    auto it = presets.find(name);
    return it == presets.end() ? nullptr : it->second;
}

// the first of `keys` present in the body, or nullptr
const json * first_field(const json & body, std::initializer_list<const char *> keys) {
    for (const char * k : keys) {
        if (body.contains(k) && !body.at(k).is_null()) {
            return &body.at(k);
        }
    }
    return nullptr;
}

std::string field_str(const json & v, const char * key) {
    if (!v.is_string()) {
        throw std::invalid_argument(std::string("'") + key + "' must be a string");
    }
    return v.get<std::string>();
}

// object `src` merged into `dst`, the values of `src` win
void merge_json(json & dst, const json & src) {
    if (!dst.is_object() || !src.is_object()) {
        dst = src;
        return;
    }
    for (const auto & [k, v] : src.items()) {
        if (dst.contains(k) && dst.at(k).is_object() && v.is_object()) {
            merge_json(dst[k], v);
        } else {
            dst[k] = v;
        }
    }
}

// sd-server silently ignores a sampler or scheduler name it does not know, so a request asking for
// "dpmpp_2m" (A1111 / ComfyUI spelling) would run with the model's default sampler: map the common
// spellings to the sd.cpp names (src/stable-diffusion.cpp) and refuse the rest
static const char * const SD_SAMPLE_METHODS[] = {
    "euler", "euler_a", "heun", "dpm2", "dpm++2s_a", "dpm++2m", "dpm++2mv2", "ipndm", "ipndm_v", "lcm",
    "ddim_trailing", "tcd", "res_multistep", "res_2s", "er_sde", "euler_cfg_pp", "euler_a_cfg_pp",
    "euler_ge", "dpm++2m_sde", "dpm++2m_sde_bt", "lms",
};
static const char * const SD_SCHEDULERS[] = {
    "discrete", "karras", "exponential", "ays", "gits", "sgm_uniform", "simple", "smoothstep",
    "kl_optimal", "lcm", "bong_tangent", "ltx2", "logit_normal", "flux2", "flux", "beta", "llada_image",
};

template <size_t N>
static std::string sd_known_name(const char * const (&names)[N], const std::string & name, const char * field) {
    for (const char * n : names) {
        if (name == n) {
            return name;
        }
    }
    std::string list;
    for (const char * n : names) {
        list += list.empty() ? "" : ", ";
        list += n;
    }
    throw std::invalid_argument(std::string("unknown '") + field + "' value '" + name + "', expected one of: " + list);
}

static std::string sd_sample_method_name(std::string name) {
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    // "Euler a" / "DPM++ 2S a" (A1111 labels)
    if (name.size() > 2 && name.compare(name.size() - 2, 2, " a") == 0) {
        name.replace(name.size() - 2, 2, "_a");
    }
    name.erase(std::remove(name.begin(), name.end(), ' '), name.end());
    auto replace_all = [&](const std::string & from, const std::string & to) {
        for (size_t pos = 0; (pos = name.find(from, pos)) != std::string::npos; pos += to.size()) {
            name.replace(pos, from.size(), to);
        }
    };
    replace_all("dpmpp_", "dpm++");   // ComfyUI: dpmpp_2m, dpmpp_2m_sde, dpmpp_2s_ancestral
    replace_all("dpmpp", "dpm++");
    replace_all("_ancestral", "_a");  // ComfyUI: euler_ancestral
    if (name == "dpm_2") {
        name = "dpm2";
    } else if (name == "ddim") {
        name = "ddim_trailing";
    }
    return sd_known_name(SD_SAMPLE_METHODS, name, "sampler_name");
}

static std::string sd_scheduler_name(std::string name) {
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    std::replace(name.begin(), name.end(), ' ', '_');
    if (name == "normal") {
        name = "discrete"; // what sd-server's sdapi route maps "normal" to
    }
    return sd_known_name(SD_SCHEDULERS, name, "scheduler");
}

// The sampling fields at the top of an image or video request, as the native JSON of sd-server
// (the sd_cpp_extra_args / vid_gen body). The fields it takes are removed from `body`.
// Form fields are strings, so numbers are converted.
json native_sampling_fields(json & body) {
    json native = json::object();
    json sample = json::object();
    std::vector<const char *> used;
    auto take = [&](std::initializer_list<const char *> keys) -> const json * {
        for (const char * k : keys) {
            if (body.contains(k) && !body.at(k).is_null()) {
                used.push_back(k);
                return &body.at(k);
            }
        }
        return nullptr;
    };
    auto num = [&](std::initializer_list<const char *> keys, const char * native_key, json & dst, bool integer) {
        for (const char * k : keys) {
            if (body.contains(k) && !body.at(k).is_null()) {
                const double v = field_num(body, k, 0);
                if (integer) {
                    if (v != std::floor(v)) {
                        throw std::invalid_argument(std::string("'") + k + "' must be an integer");
                    }
                    dst[native_key] = (int64_t) v;
                } else {
                    dst[native_key] = v;
                }
                used.push_back(k);
                return;
            }
        }
    };
    json guidance = json::object();
    num({"steps", "sample_steps"},                   "sample_steps",       sample,   true);
    num({"cfg_scale", "txt_cfg"},                    "txt_cfg",            guidance, false);
    num({"img_cfg_scale", "img_cfg"},                "img_cfg",            guidance, false);
    num({"guidance", "distilled_guidance"},          "distilled_guidance", guidance, false);
    num({"flow_shift"},                              "flow_shift",         sample,   false);
    num({"eta"},                                     "eta",                sample,   false);
    num({"seed"},                                    "seed",               native,   true);
    num({"clip_skip"},                               "clip_skip",          native,   true);
    num({"strength"},                                "strength",           native,   false);
    if (!guidance.empty()) {
        sample["guidance"] = guidance;
    }
    if (const json * v = take({"sampler_name", "sample_method", "sampling_method"})) {
        sample["sample_method"] = sd_sample_method_name(field_str(*v, "sampler_name"));
    }
    if (const json * v = take({"scheduler"})) {
        sample["scheduler"] = sd_scheduler_name(field_str(*v, "scheduler"));
    }
    if (const json * v = take({"negative_prompt"})) {
        native["negative_prompt"] = field_str(*v, "negative_prompt");
    }
    if (const json * v = take({"sigmas", "custom_sigmas"})) {
        // an array of numbers, a list "1.0,0.5,0.0" or the name of a preset of sd-cli
        json arr = json::array();
        json in  = *v;
        if (in.is_string()) {
            std::string str = in.get<std::string>();
            if (const char * preset = sigmas_preset(str)) {
                str = preset;
            }
            const json parsed = json::parse_no_throw(str.empty() || str.front() == '[' ? str : "[" + str + "]");
            if (parsed.is_discarded()) {
                throw std::invalid_argument("'sigmas' must be an array of numbers, a comma separated list or a preset name");
            }
            in = parsed;
        }
        if (!in.is_array()) {
            throw std::invalid_argument("'sigmas' must be an array of numbers, a comma separated list or a preset name");
        }
        for (const auto & x : in) {
            if (!x.is_number()) {
                throw std::invalid_argument("'sigmas' must only hold numbers");
            }
            arr.push_back(x);
        }
        if (arr.size() < 2) {
            throw std::invalid_argument("'sigmas' needs at least two values");
        }
        sample["custom_sigmas"] = arr;
    }
    if (!sample.empty()) {
        native["sample_params"] = sample;
    }
    for (const char * k : used) {
        body.erase(k);
    }
    return native;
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
    bool        stored       = false; // the file is in the media folder
    bool        store_failed = false; // saving it failed, not tried again
    std::string file;                 // its name in the media folder

    bool is_running() const { return status == "queued" || status == "in_progress"; }
};

// an async image generation: a worker thread of the bridge runs the same request as the synchronous API
struct image_job {
    std::string id;
    int64_t     created_at   = 0;  // unix seconds
    int64_t     completed_at = 0;
    int64_t     done_ms      = 0;  // steady clock, when it was done
    std::string status       = "queued"; // queued, in_progress, completed, failed
    int         progress     = 0;
    std::string error_code;
    std::string error_message;
    json        data         = nullptr; // data[] of the result: b64_json or url
    json        extra        = json::object(); // the other fields of the answer of sd-server
    std::atomic<bool> cancel{false};

    bool is_running() const { return status == "queued" || status == "in_progress"; }
};

class sd_bridge {
public:
    sd_bridge(const common_params & params, server_role & role, std::string alias, std::string sd_exe)
            : params(params), role(role), alias(std::move(alias)), sd_exe(std::move(sd_exe)) {
        managed = role.is_managed_by_router();
        server_sd_build_args(params); // throws on a bad --sd-args
        last_activity = now_ms();
    }

    const common_params & params;
    server_role         & role;
    const std::string     alias;
    const std::string     sd_exe; // the sd-server executable
    bool                  managed = false;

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
        std::map<std::string, std::thread> workers;
        {
            std::lock_guard<std::mutex> lk(mtx);
            stopping = true;
            p = proc;
            for (auto & [id, j] : img_jobs) {
                j->cancel.store(true);
            }
            workers.swap(img_threads);
            cv.notify_all();
        }
        if (p) {
            p->kill();
        }
        for (auto & [id, t] : workers) {
            if (t.joinable()) {
                t.join();
            }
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

    // the video object plus the file of the media folder, once it is stored
    json video_json_stored(const video_job & j) const {
        json o = video_json(j);
        if (!j.file.empty()) {
            o["file"] = j.file;
        }
        return o;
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

    //
    // async image jobs
    //

    std::mutex img_run; // sd-server makes one image at a time: a job waits here as "queued"

    bool is_stopping() {
        std::lock_guard<std::mutex> lk(mtx);
        return stopping;
    }

    json image_json(const image_job & j, bool with_data) const {
        json out = j.extra.is_object() ? j.extra : json::object();
        out.erase("data");
        json err = nullptr;
        if (j.status == "failed") {
            err = {{"code", j.error_code.empty() ? "generation_failed" : j.error_code}, {"message", j.error_message}};
        }
        out["id"]           = make_job_id("img_", alias, j.id);
        out["object"]       = "image.generation";
        out["model"]        = alias;
        out["status"]       = j.status;
        out["progress"]     = j.progress;
        out["created_at"]   = j.created_at;
        out["completed_at"] = j.completed_at > 0 ? json(j.completed_at) : json(nullptr);
        out["error"]        = err;
        if (with_data && j.status == "completed") {
            out["data"] = j.data;
        }
        return out;
    }

    // register the job and run `worker` on its own thread; returns the job as the API shows it
    json add_image_job(const std::function<void(const std::shared_ptr<image_job> &)> & worker) {
        auto j = std::make_shared<image_job>();
        j->created_at = unix_s();
        json out;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (stopping) {
                throw std::runtime_error("server is shutting down");
            }
            static std::atomic<uint64_t> counter{0};
            char id[40];
            snprintf(id, sizeof(id), "%llx%04llx", (unsigned long long) unix_s(), (unsigned long long) (counter.fetch_add(1) & 0xffff));
            j->id = id;
            img_jobs[j->id] = j;
            img_workers++;
            out = image_json(*j, false);
            img_threads[j->id] = std::thread([this, j, worker]() {
                try {
                    worker(j);
                } catch (const std::exception & e) {
                    update_image_job(j, [&](image_job & x) { fail_image(x, "generation_failed", e.what()); });
                }
                {
                    std::lock_guard<std::mutex> lk2(mtx);
                    img_finished.push_back(j->id);
                    if (img_workers > 0) {
                        img_workers--;
                    }
                    last_activity = now_ms();
                }
                report_busy();
            });
        }
        report_busy();
        return out;
    }

    void update_image_job(const std::shared_ptr<image_job> & j, const std::function<void(image_job &)> & fn) {
        std::lock_guard<std::mutex> lk(mtx);
        fn(*j);
    }

    static void fail_image(image_job & j, const std::string & code, const std::string & message) {
        if (!j.is_running()) {
            return;
        }
        j.status        = "failed";
        j.error_code    = code;
        j.error_message = message;
        j.completed_at  = unix_s();
        j.done_ms       = now_ms();
    }

    std::shared_ptr<image_job> get_image_job(const std::string & id) {
        std::lock_guard<std::mutex> lk(mtx);
        auto it = img_jobs.find(id);
        return it == img_jobs.end() ? nullptr : it->second;
    }

    // a snapshot of the job under the lock
    bool snapshot_image_job(const std::string & id, json & out, bool with_data) {
        std::lock_guard<std::mutex> lk(mtx);
        auto it = img_jobs.find(id);
        if (it == img_jobs.end()) {
            return false;
        }
        out = image_json(*it->second, with_data);
        return true;
    }

    std::vector<json> list_image_jobs() {
        std::lock_guard<std::mutex> lk(mtx);
        std::vector<std::shared_ptr<image_job>> v;
        for (const auto & [id, j] : img_jobs) {
            v.push_back(j);
        }
        std::sort(v.begin(), v.end(), [](const std::shared_ptr<image_job> & a, const std::shared_ptr<image_job> & b) {
            return a->created_at > b->created_at;
        });
        std::vector<json> out;
        for (const auto & j : v) {
            out.push_back(image_json(*j, false));
        }
        return out;
    }

    // cancel (best effort: sd-server may finish what it started) and forget; false when unknown
    bool delete_image_job(const std::string & id) {
        {
            std::lock_guard<std::mutex> lk(mtx);
            auto it = img_jobs.find(id);
            if (it == img_jobs.end()) {
                return false;
            }
            it->second->cancel.store(true);
            img_jobs.erase(it);
        }
        return true;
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
    std::map<std::string, std::shared_ptr<image_job>> img_jobs;
    std::map<std::string, std::thread> img_threads; // the workers of the async image jobs, joined once they are done
    std::vector<std::string> img_finished;          // the ids of the workers that ended, see tick_images()
    int                     img_workers  = 0;       // workers that still run, also of the jobs that were deleted
    std::vector<std::string> vid_formats;
    std::vector<std::string> supported_modes; // img_gen / vid_gen, from the capabilities of sd-server
    bool                    busy_reported = false;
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
        if (img_workers > 0) {
            return true;
        }
        const int64_t t = now_ms();
        for (const auto & [id, j] : jobs) {
            if (j.is_running()) {
                return true;
            }
            if (j.status == "completed" && !j.fetched && !j.stored && t - j.done_ms < SD_RETAIN_DONE_MS) {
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
            busy = img_workers > 0;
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

    // start sd-server and wait until it is ready. Only one thread starts at a time (state STARTING).
    std::shared_ptr<sd_proc> start(int & out_port) {
        if (sd_exe.empty()) {
            throw std::runtime_error("sd-server executable not found, use --sd-server or put it next to llama-server");
        }
        out_port = common_http_get_free_port();
        if (out_port <= 0) {
            throw std::runtime_error("failed to get a port number for sd-server");
        }
        std::vector<std::string> args = { sd_exe, "--listen-ip", "127.0.0.1", "--listen-port", std::to_string(out_port) };
        const std::vector<std::string> sd_args = server_sd_build_args(params);
        args.insert(args.end(), sd_args.begin(), sd_args.end());

        SRV_INF("spawning %s for model name=%s on port %d\n", fs::path(sd_exe).filename().string().c_str(), alias.c_str(), out_port);
        for (const auto & a : args) {
            SRV_INF("  %s\n", a.c_str());
        }
        auto p = std::make_shared<sd_proc>();
        if (!p->sp.sproc.create(args, subprocess_option_no_window | subprocess_option_inherit_environment)) {
            throw std::runtime_error("failed to spawn sd-server: " + sd_exe);
        }
        p->start_log_thread();
        try {
            wait_ready(*p, out_port);
            fetch_capabilities(out_port);
        } catch (...) {
            p->kill();
            throw;
        }
        SRV_INF("model name=%s is served by %s\n", alias.c_str(), sd_exe.c_str());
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
                throw std::runtime_error("sd-server exited while starting:\n" + p.tail_str());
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

    // join the finished workers, forget the old results of the image jobs, delete the old media files
    void tick_images() {
        std::vector<std::thread> done;
        {
            std::lock_guard<std::mutex> lk(mtx);
            const int64_t t = now_ms();
            for (auto it = img_jobs.begin(); it != img_jobs.end();) {
                if (!it->second->is_running() && t - it->second->done_ms > SD_RETAIN_DONE_MS) {
                    it = img_jobs.erase(it);
                } else {
                    ++it;
                }
            }
            for (const auto & id : img_finished) {
                auto it = img_threads.find(id);
                if (it != img_threads.end()) {
                    done.push_back(std::move(it->second));
                    img_threads.erase(it);
                }
            }
            img_finished.clear();
        }
        for (auto & t : done) {
            if (t.joinable()) {
                t.join();
            }
        }
        media_cleanup(params);
    }

    // write the videos that are done to the media folder, whether or not a client asks for them
    void persist_videos() {
        std::vector<std::string> todo;
        int p = 0;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (state != state_t::RUNNING) {
                return;
            }
            p = port;
            for (const auto & [id, j] : jobs) {
                if (j.status == "completed" && !j.stored && !j.store_failed) {
                    todo.push_back(id);
                }
            }
        }
        for (const auto & id : todo) {
            std::string data, mime;
            sd_reply m = sd_call(p, "GET", "/sdcpp/v1/jobs/" + id + "/media", "", 600);
            if (m.status == 200) {
                data = std::move(m.body);
                mime = m.content_type;
            } else {
                const sd_reply r = sd_call(p, "GET", "/sdcpp/v1/jobs/" + id, "", 600);
                const json st = r.status == 200 ? json::parse_no_throw(r.body) : json();
                const json result = st.is_object() ? json_value(st, "result", json::object()) : json::object();
                const std::string b64 = result.is_object() ? json_value(result, "b64_json", std::string()) : std::string();
                if (!b64.empty()) {
                    data = base64::decode(b64);
                    mime = json_value(result, "mime_type", std::string());
                }
            }
            video_job j;
            if (!get_job(id, j)) {
                continue; // deleted meanwhile
            }
            bool ok = false;
            std::string file;
            if (!data.empty()) {
                try {
                    media_cleanup(params);
                    const std::string vid  = server_sd_make_video_id(alias, id);
                    const std::string stem = video_stem(vid);
                    file = stem + "." + video_ext_from_mime(mime.empty() ? j.mime_type : mime);
                    const fs::path dir = server_media_dir(params);
                    fs_write_atomic(dir / file, data);
                    j.file = file;
                    const json rec = {{"video", video_json_stored(j)}, {"file", file}};
                    fs_write_atomic(dir / (stem + ".meta"), rec.dump());
                    ok = true;
                    SRV_INF("model name=%s: video %s saved to %s\n", alias.c_str(), vid.c_str(), (dir / file).string().c_str());
                } catch (const std::exception & e) {
                    SRV_ERR("model name=%s: cannot save the video %s: %s\n", alias.c_str(), id.c_str(), e.what());
                }
            } else {
                SRV_ERR("model name=%s: sd-server returned no data for the video %s\n", alias.c_str(), id.c_str());
            }
            std::lock_guard<std::mutex> lk(mtx);
            auto it = jobs.find(id);
            if (it != jobs.end()) {
                it->second.stored       = ok;
                it->second.store_failed = !ok;
                it->second.file         = ok ? file : std::string();
            }
        }
    }

    void tick() {
        tick_images();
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
        persist_videos();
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

// true for true, "true" and 1, the forms of a boolean that a multipart form delivers
bool field_true(const json & body, const char * key) {
    if (!body.contains(key)) {
        return false;
    }
    const json & v = body.at(key);
    if (v.is_boolean()) {
        return v.get<bool>();
    }
    if (v.is_number()) {
        return v.get<double>() != 0;
    }
    if (v.is_string()) {
        const std::string t = sd_lower(v.get<std::string>());
        return t == "true" || t == "1";
    }
    return false;
}

// the value of a request header, whatever its case
std::string req_header(const server_http_req & req, const char * name) {
    for (const auto & [k, v] : req.headers) {
        if (sd_lower(k) == name) {
            return v;
        }
    }
    return "";
}

// the first element of a header that a chain of proxies made a list, if it is fit for a URL
std::string forwarded_value(std::string v, bool is_host) {
    v = v.substr(0, v.find(','));
    const size_t a = v.find_first_not_of(" \t");
    const size_t z = v.find_last_not_of(" \t");
    v = a == std::string::npos ? "" : v.substr(a, z - a + 1);
    for (char c : v) {
        const bool ok = std::isalnum((unsigned char) c) || c == '.' || c == '-' || c == '_' || (is_host && (c == ':' || c == '[' || c == ']'));
        if (!ok) {
            return "";
        }
    }
    return v;
}

// the base of the links to the media: --media-base-url, else what the client used to reach the server
// (the router passes X-Forwarded-Host / X-Forwarded-Proto on), else a link without a host
std::string media_base_url(const common_params & params, const server_http_req & req) {
    if (!params.media_base_url.empty()) {
        std::string u = params.media_base_url;
        while (!u.empty() && u.back() == '/') {
            u.pop_back();
        }
        return u;
    }
    std::string host  = forwarded_value(req_header(req, "x-forwarded-host"), true);
    std::string proto = sd_lower(forwarded_value(req_header(req, "x-forwarded-proto"), false));
    if (host.empty()) {
        host = forwarded_value(req_header(req, "host"), true);
    }
    if (host.empty()) {
        return "";
    }
    if (proto != "http" && proto != "https") {
        proto = !params.ssl_file_key.empty() && !params.ssl_file_cert.empty() ? "https" : "http";
    }
    return proto + "://" + host;
}

// a request to the image API of sd-server, as the handlers prepared it
struct image_request {
    std::string path;
    std::string body;
    std::string format; // response_format: b64_json or url
    std::string base_url;
    int32_t     timeout = 0;
    std::vector<std::pair<std::string, uploaded_file>> files;
};

// the extension of an image, from its first bytes, else from the output_format of the answer
std::string image_ext(const std::string & raw, const json & answer) {
    if (raw.size() > 8 && raw.compare(0, 4, "\x89PNG") == 0) {
        return "png";
    }
    if (raw.size() > 3 && (unsigned char) raw[0] == 0xff && (unsigned char) raw[1] == 0xd8) {
        return "jpeg";
    }
    if (raw.size() > 12 && raw.compare(0, 4, "RIFF") == 0 && raw.compare(8, 4, "WEBP") == 0) {
        return "webp";
    }
    const std::string f = answer.is_object() ? json_value(answer, "output_format", std::string()) : std::string();
    return f == "jpeg" || f == "jpg" ? "jpeg" : f == "webp" ? "webp" : "png";
}

// response_format = url: the images of the answer go to the media folder, the entries link to them
void images_to_urls(const common_params & params, json & answer, const std::string & base_url) {
    if (!answer.is_object() || !answer.contains("data") || !answer.at("data").is_array()) {
        throw std::runtime_error("sd-server returned no images");
    }
    for (auto & item : answer["data"]) {
        if (!item.is_object() || !item.contains("b64_json") || !item.at("b64_json").is_string()) {
            continue;
        }
        const std::string raw = base64::decode(item.at("b64_json").get<std::string>());
        const std::string file = media_save(params, raw, image_ext(raw, answer));
        item.erase("b64_json");
        item["url"] = base_url + "/v1/media/" + file;
    }
}

// send the request to sd-server and read the whole answer; status 0 when `stop` ended it
sd_reply call_sd_images(int port, const image_request & r, const std::function<bool()> & stop) {
    std::map<std::string, std::string> headers = {{"Content-Type", "application/json"}};
    server_http_proxy proxy("POST", "http", "127.0.0.1", port, r.path, headers, r.body, r.files, stop, r.timeout, r.timeout);
    sd_reply out;
    std::string chunk;
    while (true) {
        chunk.clear();
        const bool more = proxy.next(chunk);
        out.body += chunk;
        if (!more) {
            break;
        }
    }
    out.status       = stop() ? 0 : proxy.status;
    out.content_type = proxy.content_type;
    return out;
}

// the answer of sd-server as the answer of the API, an error as the exception
json image_answer(const common_params & params, const sd_reply & rep, const image_request & r) {
    if (rep.status != 200) {
        throw std::runtime_error(sd_error_message(rep.body));
    }
    json answer = json::parse_no_throw(rep.body);
    if (!answer.is_object()) {
        throw std::runtime_error("sd-server returned an invalid answer");
    }
    if (r.format == "url") {
        images_to_urls(params, answer, r.base_url);
    }
    return answer;
}

// body of the worker of an async image job
void run_image_job(sd_bridge & b, const std::shared_ptr<image_job> & j, const image_request & r) {
    const auto stop = [&b, &j]() { return j->cancel.load() || b.is_stopping(); };
    std::unique_lock<std::mutex> turn(b.img_run, std::defer_lock);
    while (!turn.try_lock()) {
        if (stop()) {
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    if (stop()) {
        return;
    }
    b.update_image_job(j, [](image_job & x) { x.status = "in_progress"; });
    lease_guard lease(b); // starts sd-server if it sleeps
    const sd_reply rep = call_sd_images(lease.port, r, stop);
    if (stop()) {
        return; // deleted, or the server stops
    }
    try {
        json answer = image_answer(b.params, rep, r);
        b.update_image_job(j, [&](image_job & x) {
            x.data         = answer.at("data");
            x.extra        = answer;
            x.status       = "completed";
            x.progress     = 100;
            x.completed_at = unix_s();
            x.done_ms      = now_ms();
        });
    } catch (const std::exception & e) {
        b.update_image_job(j, [&](image_job & x) { sd_bridge::fail_image(x, rep.status >= 400 ? "sd_server_error" : "generation_failed", e.what()); });
    }
}

// POST /v1/images/generations and /v1/images/edits
server_http_res_ptr handle_images(sd_bridge & b, const server_http_req & req, const std::string & path) {
    json body = json::parse(req.body);
    if (!body.is_object()) {
        throw std::invalid_argument("the body must be a JSON object or a multipart form");
    }
    const std::string fmt = json_value(body, "response_format", std::string("b64_json"));
    if (fmt != "b64_json" && fmt != "url") {
        return make_err(400, "response_format '" + fmt + "' is not supported, expected b64_json or url");
    }
    body.erase("response_format");
    // extension of the API: answer at once with a job to poll at /v1/images/{id}
    const bool async = field_true(body, "async");
    body.erase("async");

    // steps, cfg_scale, sampler_name... are native options of sd-server, which only reads the prompt and size
    json native = native_sampling_fields(body);
    if (!body.contains("size") && body.contains("width") && body.contains("height")) {
        body["size"] = std::to_string((int) field_num(body, "width", 0)) + "x" + std::to_string((int) field_num(body, "height", 0));
    }
    body.erase("width");
    body.erase("height");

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

    // sd-server takes its native options in a tag of the prompt; extra_body wins over the fields above
    if (body.contains("extra_body")) {
        const json extra = parse_json_field(body.at("extra_body"));
        body.erase("extra_body");
        if (!extra.is_object()) {
            throw std::invalid_argument("'extra_body' must be an object");
        }
        merge_json(native, extra);
    }
    if (!native.empty()) {
        body["prompt"] = json_value(body, "prompt", std::string()) + "<sd_cpp_extra_args>" + native.dump() + "</sd_cpp_extra_args>";
    }

    if (fmt == "b64_json" && !async) {
        return forward_to_sd(b, req, path, body.dump(), b.params.timeout_read, files);
    }
    image_request r;
    r.path     = path;
    r.body     = body.dump();
    r.format   = fmt;
    r.base_url = media_base_url(b.params, req);
    r.timeout  = b.params.timeout_read;
    r.files    = std::move(files);
    if (async) {
        // 202: the generation goes on after the answer
        return make_res(202, b.add_image_job([&b, r = std::move(r)](const std::shared_ptr<image_job> & j) {
            run_image_job(b, j, r);
        }));
    }
    lease_guard lease(b);
    const sd_reply rep = call_sd_images(lease.port, r, req.should_stop);
    if (rep.status == 0) {
        return make_err(499, "request cancelled");
    }
    if (rep.status != 200) {
        return make_err(rep.status >= 400 && rep.status < 600 ? rep.status : 502, sd_error_message(rep.body));
    }
    try {
        return make_res(200, image_answer(b.params, rep, r));
    } catch (const std::exception & e) {
        return make_err(502, e.what());
    }
}

// the async image jobs: GET /v1/images/{id}, GET /v1/images, DELETE /v1/images/{id}
bool resolve_image(sd_bridge & b, const server_http_req & req, std::string & job_id, server_http_res_ptr & res) {
    std::string model;
    const std::string id = req.get_param("id");
    if (!parse_image_id(id, model, job_id) || !b.get_image_job(job_id)) {
        res = make_err(404, "image '" + id + "' not found (expired, deleted, or the model went to sleep)");
        return false;
    }
    return true;
}

server_http_res_ptr handle_image_get(sd_bridge & b, const server_http_req & req) {
    std::string job_id;
    server_http_res_ptr err;
    if (!resolve_image(b, req, job_id, err)) {
        return err;
    }
    json out;
    if (!b.snapshot_image_job(job_id, out, true)) {
        return make_err(404, "image not found");
    }
    return make_res(200, out);
}

server_http_res_ptr handle_image_list(sd_bridge & b, const server_http_req &) {
    json data = json::array();
    for (const auto & j : b.list_image_jobs()) {
        data.push_back(j);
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

server_http_res_ptr handle_image_delete(sd_bridge & b, const server_http_req & req) {
    std::string job_id;
    server_http_res_ptr err;
    if (!resolve_image(b, req, job_id, err)) {
        return err;
    }
    b.delete_image_job(job_id);
    return make_res(200, {
        {"id",      req.get_param("id")},
        {"object",  "image.generation.deleted"},
        {"deleted", true},
    });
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
    // steps, cfg_scale, sampler_name, scheduler, sigmas, flow_shift, eta, seed, negative_prompt...
    {
        json fields = native_sampling_fields(body);
        fields.erase("strength");
        merge_json(native, fields);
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
        merge_json(native, extra);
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
    if (auto stored = server_sd_stored_video(b.params, req, false, false)) {
        return stored;
    }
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
    for (const auto & j : b.list_jobs()) {
        b.refresh_job(j.id);
    }
    std::set<std::string> seen;
    std::vector<json> items;
    for (const auto & j : b.list_jobs()) {
        json o = b.video_json_stored(j);
        seen.insert(o.at("id").get<std::string>());
        items.push_back(o);
    }
    for (const auto & o : server_sd_list_stored(b.params, b.alias)) {
        if (!seen.count(o.at("id").get<std::string>())) {
            items.push_back(o);
        }
    }
    std::stable_sort(items.begin(), items.end(), [](const json & x, const json & y) {
        return json_value(x, "created_at", (int64_t) 0) > json_value(y, "created_at", (int64_t) 0);
    });
    json data = json::array();
    for (const auto & o : items) {
        data.push_back(o);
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
    if (auto stored = server_sd_stored_video(b.params, req, true, false)) {
        return stored;
    }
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
    {
        std::string model, jid;
        if (parse_video_id(req.get_param("id"), model, jid)) {
            b.erase_job(jid);
        }
        if (auto stored = server_sd_stored_video(b.params, req, false, true)) {
            return stored; // the file of the media folder is gone; the job of sd-server is done and expires by itself
        }
    }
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

server_http_res_ptr server_sd_stored_video(const common_params & params, const server_http_req & req, bool content, bool del) {
    const std::string id = req.get_param("id");
    if (id.compare(0, 6, "video_") != 0) {
        return nullptr;
    }
    json obj;
    fs::path file;
    if (!video_stored_lookup(params, id, obj, file)) {
        return nullptr;
    }
    if (del) {
        video_stored_delete(params, id, file);
        return make_res(200, {{"id", id}, {"object", "video.deleted"}, {"deleted", true}});
    }
    if (!content) {
        return make_res(200, obj);
    }
    std::ifstream f(file, std::ios::binary);
    if (!f) {
        return nullptr;
    }
    auto res = std::make_unique<server_http_res>();
    res->content_type = media_mime(media_name_ext(file.filename().string()));
    res->data.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return res;
}

std::vector<json> server_sd_list_stored(const common_params & params, const std::string & alias) {
    std::vector<json> out;
    std::error_code ec;
    const fs::path dir = server_media_dir(params);
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        if (!media_is_meta(it->path().filename().string())) {
            continue;
        }
        std::ifstream f(it->path(), std::ios::binary);
        const json m = json::parse_no_throw(std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()));
        if (!m.is_object() || !m.contains("video") || !m.at("video").is_object() || !m.contains("file")) {
            continue;
        }
        const json & v = m.at("video");
        if (json_value(v, "model", std::string()) != alias) {
            continue;
        }
        if (!fs::is_regular_file(dir / m.at("file").get<std::string>(), ec)) {
            continue;
        }
        out.push_back(v);
    }
    return out;
}

server_http_res_ptr server_media_get(const common_params & params, const server_http_req & req) {
    const std::string name = req.get_param("name");
    const std::string ext  = media_name_ext(name);
    if (ext.empty()) {
        return make_err(404, "media not found");
    }
    media_cleanup(params);
    const fs::path file = fs::path(server_media_dir(params)) / name;
    std::error_code ec;
    if (!fs::is_regular_file(file, ec)) {
        return make_err(404, "media not found");
    }
    if (params.media_ttl > 0) {
        const auto mtime = fs::last_write_time(file, ec);
        if (!ec && fs::file_time_type::clock::now() - mtime > std::chrono::seconds(params.media_ttl)) {
            fs::remove(file, ec);
            return make_err(404, "media not found (expired)");
        }
    }
    std::ifstream f(file, std::ios::binary);
    if (!f) {
        return make_err(404, "media not found");
    }
    auto res = std::make_unique<server_http_res>();
    res->content_type = media_mime(ext);
    res->data.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return res;
}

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
    std::string sd_exe = server_sd_find_server(params);
    if (sd_exe.empty()) {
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
        bridge = std::make_unique<sd_bridge>(params, role, alias, std::move(sd_exe));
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
    ctx_http.get ("/v1/images",             wrap([&](const server_http_req & req) { return handle_image_list(b, req);    }));
    ctx_http.get ("/v1/images/:id",         wrap([&](const server_http_req & req) { return handle_image_get(b, req);     }));
    ctx_http.del ("/v1/images/:id",         wrap([&](const server_http_req & req) { return handle_image_delete(b, req);  }));
    ctx_http.get ("/v1/media/:name",        wrap([&](const server_http_req & req) { return server_media_get(params, req); }));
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
            {"meta",         {{"sd_type", sd_type}}},
        });
    }
    SRV_INF("model name=%s ready (%s generation)\n", alias.c_str(), sd_type.c_str());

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
