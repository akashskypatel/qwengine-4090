#include "serve/media_loader.h"

#include "serve/request.h"

#include <spdlog/spdlog.h>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "stb_image.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <list>
#include <mutex>
#include <spawn.h>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <unordered_map>

extern char** environ;

namespace qwengine::serve {
namespace {

constexpr std::size_t kMaxMediaBytes      = 256ULL << 20;  // 256 MiB
constexpr std::int32_t kPatchSize         = 16;
constexpr std::int32_t kMergeSize         = 2;
constexpr std::int32_t kTemporalPatchSize = 2;
constexpr std::int32_t kFactor            = kPatchSize * kMergeSize;  // 32
constexpr std::size_t kMediaCacheEntries  = 16;

[[noreturn]] void media_error(std::string message) {
    ApiError err;
    err.status  = 400;
    err.param   = "messages";
    err.code    = "invalid_media";
    err.message = std::move(message);
    throw ApiException(std::move(err));
}

std::uint64_t fnv1a_64(const void* data, std::size_t len, std::uint64_t seed = 14695981039346656037ULL) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    std::uint64_t h = seed;
    for (std::size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

// IEEE-754 FP32 -> BF16 round-to-nearest-even (exact match to PyTorch .to(torch.bfloat16)).
inline std::uint16_t float_to_bf16_rn(float f) noexcept {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<std::uint16_t>((u >> 16) | 0x0040u);  // quiet NaN
    }
    const std::uint32_t lsb = (u >> 16) & 1u;
    const std::uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<std::uint16_t>((u + rounding_bias) >> 16);
}

std::int64_t env_i64(const char* name, std::int64_t fallback) {
    if (const char* v = std::getenv(name)) {
        if (*v != '\0') {
            try {
                return std::stoll(v);
            } catch (...) {}
        }
    }
    return fallback;
}

double env_double(const char* name, double fallback) {
    if (const char* v = std::getenv(name)) {
        if (*v != '\0') {
            try {
                return std::stod(v);
            } catch (...) {}
        }
    }
    return fallback;
}

bool env_flag_enabled(const char* name, bool fallback) {
    if (const char* v = std::getenv(name)) {
        if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "off") == 0) {
            return false;
        }
        if (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "on") == 0) {
            return true;
        }
    }
    return fallback;
}

std::string find_executable(const char* env_var, std::initializer_list<const char*> candidates) {
    if (env_var != nullptr) {
        if (const char* v = std::getenv(env_var); v != nullptr && *v != '\0') {
            if (::access(v, X_OK) == 0) return v;
        }
    }
    for (const char* c : candidates) {
        if (c[0] == '/') {
            if (::access(c, X_OK) == 0) return c;
        } else {
            if (const char* path_env = std::getenv("PATH")) {
                std::stringstream ss(path_env);
                std::string dir;
                while (std::getline(ss, dir, ':')) {
                    if (dir.empty()) continue;
                    std::string full = dir + "/" + c;
                    if (::access(full.c_str(), X_OK) == 0) return full;
                }
            }
        }
    }
    return {};
}

std::string find_ffmpeg() {
    return find_executable("QWENGINE_FFMPEG",
                           {"/srv/ssd-large/share/qwengine-ada/.tools/bin/ffmpeg",
                            "/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "ffmpeg"});
}

std::string find_ffprobe() {
    return find_executable("QWENGINE_FFPROBE",
                           {"/srv/ssd-large/share/qwengine-ada/.tools/bin/ffprobe",
                            "/opt/homebrew/bin/ffprobe", "/usr/local/bin/ffprobe", "ffprobe"});
}

std::string find_whisper_bin() {
    return find_executable("QWENGINE_WHISPER_BIN",
                           {"/srv/ssd-large/share/qwengine-ada/.tools/bin/qwengine-transcribe"});
}

// Safe subprocess execution via posix_spawnp (zero shell interpolation, and crucially uses
// CLONE_VM|CLONE_VFORK on Linux so spawning from a 50+ GiB CUDA-pinned hugepage process takes
// <1 ms instead of ~10 s per fork() copying page tables under mmap_lock).
struct ProcResult {
    int exit_code = -1;
    std::vector<std::uint8_t> stdout_bytes;
};

ProcResult run_process_capture(const std::vector<std::string>& args, std::size_t max_bytes) {
    ProcResult res;
    if (args.empty()) return res;
    int pipefd[2];
    if (::pipe(pipefd) != 0) {
        throw std::runtime_error("media_loader: pipe() failed");
    }
    // Mark read end CLOEXEC so the child does not keep it open.
    ::fcntl(pipefd[0], F_SETFD, FD_CLOEXEC);

    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addclose(&actions, pipefd[0]);
    posix_spawn_file_actions_adddup2(&actions, pipefd[1], STDOUT_FILENO);
    posix_spawn_file_actions_addclose(&actions, pipefd[1]);
    posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);

    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (const auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
    argv.push_back(nullptr);

    pid_t pid = -1;
    const int rc = ::posix_spawnp(&pid, argv[0], &actions, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    ::close(pipefd[1]);
    if (rc != 0) {
        ::close(pipefd[0]);
        return res;
    }

    std::uint8_t buf[65536];
    for (;;) {
        const ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
        if (n <= 0) break;
        const std::size_t avail =
            res.stdout_bytes.size() < max_bytes ? (max_bytes - res.stdout_bytes.size()) : 0;
        const std::size_t take = std::min<std::size_t>(static_cast<std::size_t>(n), avail);
        if (take > 0) {
            res.stdout_bytes.insert(res.stdout_bytes.end(), buf, buf + take);
        }
    }
    ::close(pipefd[0]);
    int status = 0;
    ::waitpid(pid, &status, 0);
    if (WIFEXITED(status)) res.exit_code = WEXITSTATUS(status);
    return res;
}

// RAII temporary file on /tmp.
struct TempFile {
    std::filesystem::path path;
    ~TempFile() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }
};

TempFile make_temp_file(const char* prefix, const char* ext) {
    static std::atomic<std::uint64_t> counter{0};
    const std::uint64_t id = counter.fetch_add(1, std::memory_order_relaxed);
    TempFile tf;
    tf.path = std::filesystem::temp_directory_path() /
              (std::string(prefix) + "_" + std::to_string(::getpid()) + "_" + std::to_string(id) +
               ext);
    return tf;
}

// Fast standard + URL-safe base64 decoder.
std::vector<std::uint8_t> decode_base64(std::string_view input) {
    static constexpr std::int8_t kLut[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,62,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,63,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    std::vector<std::uint8_t> out;
    out.reserve((input.size() * 3) / 4 + 4);
    std::uint32_t acc = 0;
    int bits          = 0;
    for (unsigned char ch : input) {
        if (ch == '=' || std::isspace(ch)) continue;
        const std::int8_t v = kLut[ch];
        if (v < 0) media_error("invalid base64 character in media data URI");
        acc = (acc << 6) | static_cast<std::uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<std::uint8_t>((acc >> bits) & 0xFFu));
        }
    }
    return out;
}

struct AcquiredBytes {
    std::vector<std::uint8_t> bytes;
    std::string local_path;  // non-empty if backed directly by a local file on disk
    std::uint64_t hash = 0;
};

AcquiredBytes acquire_media_source(std::string_view url) {
    while (!url.empty() && std::isspace(static_cast<unsigned char>(url.front()))) url.remove_prefix(1);
    while (!url.empty() && std::isspace(static_cast<unsigned char>(url.back()))) url.remove_suffix(1);
    if (url.empty()) media_error("empty media URL");

    AcquiredBytes out;
    if (url.starts_with("data:")) {
        const auto comma = url.find(',');
        if (comma == std::string_view::npos) media_error("malformed data URI (missing comma)");
        const std::string_view header  = url.substr(0, comma);
        const std::string_view payload = url.substr(comma + 1);
        if (header.find(";base64") != std::string_view::npos) {
            out.bytes = decode_base64(payload);
        } else {
            out.bytes.assign(payload.begin(), payload.end());
        }
        if (out.bytes.empty() || out.bytes.size() > kMaxMediaBytes) {
            media_error("media payload is empty or exceeds 256 MiB limit");
        }
        out.hash = fnv1a_64(out.bytes.data(), out.bytes.size());
        return out;
    }

    if (url.starts_with("http://") || url.starts_with("https://")) {
        const std::string curl = find_executable(nullptr, {"/usr/bin/curl", "/usr/local/bin/curl", "curl"});
        if (curl.empty()) media_error("cannot fetch remote media URL: curl not found");
        const auto proc = run_process_capture(
            {curl, "-fsSL", "--max-time", "30", "--max-filesize", std::to_string(kMaxMediaBytes),
             std::string(url)},
            kMaxMediaBytes);
        if (proc.exit_code != 0 || proc.stdout_bytes.empty()) {
            media_error("failed to download remote media URL");
        }
        out.bytes = std::move(proc.stdout_bytes);
        out.hash  = fnv1a_64(out.bytes.data(), out.bytes.size());
        return out;
    }

    std::string path_str;
    if (url.starts_with("file://")) {
        path_str = std::string(url.substr(7));
    } else if (url.starts_with("/")) {
        path_str = std::string(url);
    } else {
        media_error("unsupported media URL scheme (use data:, file://, local /path, or http(s)://)");
    }

    std::error_code ec;
    const auto fsize = std::filesystem::file_size(path_str, ec);
    if (ec || fsize == 0 || fsize > kMaxMediaBytes) {
        media_error("cannot read local media file: " + path_str);
    }
    std::ifstream in(path_str, std::ios::binary);
    if (!in) media_error("cannot open local media file: " + path_str);
    out.bytes.resize(static_cast<std::size_t>(fsize));
    if (!in.read(reinterpret_cast<char*>(out.bytes.data()), static_cast<std::streamsize>(fsize))) {
        media_error("failed to read local media file: " + path_str);
    }
    out.local_path = std::move(path_str);
    out.hash       = fnv1a_64(out.bytes.data(), out.bytes.size());
    return out;
}

// Qwen3-VL / Qwen4 smart_resize: returns (h_bar, w_bar) both positive multiples of factor=32.
std::pair<std::int32_t, std::int32_t> smart_resize(std::int32_t height, std::int32_t width,
                                                   std::int64_t min_pixels,
                                                   std::int64_t max_pixels) {
    if (height <= 0 || width <= 0) media_error("invalid media dimensions");
    double h = static_cast<double>(height);
    double w = static_cast<double>(width);
    if (h < kFactor || w < kFactor) {
        const double scale = std::max(double(kFactor) / h, double(kFactor) / w);
        h                  = std::floor(h * scale);
        w                  = std::floor(w * scale);
    }
    std::int64_t h_bar = std::max<std::int64_t>(kFactor, static_cast<std::int64_t>(std::llround(h / kFactor)) * kFactor);
    std::int64_t w_bar = std::max<std::int64_t>(kFactor, static_cast<std::int64_t>(std::llround(w / kFactor)) * kFactor);
    if (h_bar * w_bar > max_pixels) {
        const double beta = std::sqrt((h * w) / static_cast<double>(max_pixels));
        h_bar = std::max<std::int64_t>(kFactor, static_cast<std::int64_t>(std::floor(h / beta / kFactor)) * kFactor);
        w_bar = std::max<std::int64_t>(kFactor, static_cast<std::int64_t>(std::floor(w / beta / kFactor)) * kFactor);
    } else if (h_bar * w_bar < min_pixels) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) / (h * w));
        h_bar = std::max<std::int64_t>(kFactor, static_cast<std::int64_t>(std::ceil(h * beta / kFactor)) * kFactor);
        w_bar = std::max<std::int64_t>(kFactor, static_cast<std::int64_t>(std::ceil(w * beta / kFactor)) * kFactor);
    }
    return {static_cast<std::int32_t>(h_bar), static_cast<std::int32_t>(w_bar)};
}

// Separable Catmull-Rom / Keys bicubic (a = -0.5, matches PIL Image.BICUBIC) on RGB8 -> RGB float [0, 255].
inline float bicubic_weight(float x) noexcept {
    x = std::fabs(x);
    constexpr float a = -0.5f;
    if (x < 1.0f) return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
    if (x < 2.0f) return ((a * x - 5.0f * a) * x + 8.0f * a) * x - 4.0f * a;
    return 0.0f;
}

std::vector<float> resize_rgb8_bicubic(const std::uint8_t* src, int src_w, int src_h, int dst_w,
                                       int dst_h) {
    if (src_w == dst_w && src_h == dst_h) {
        std::vector<float> out(std::size_t(dst_w) * dst_h * 3);
        for (std::size_t i = 0; i < out.size(); ++i) out[i] = static_cast<float>(src[i]);
        return out;
    }

    // Horizontal pass: src_h x dst_w x 3
    std::vector<float> tmp(std::size_t(src_h) * dst_w * 3, 0.0f);
    const float scale_x   = static_cast<float>(src_w) / static_cast<float>(dst_w);
    const float support_x = (scale_x > 1.0f) ? (2.0f * scale_x) : 2.0f;
    const float inv_s_x   = (scale_x > 1.0f) ? (1.0f / scale_x) : 1.0f;

    struct Tap {
        int idx;
        float w;
    };
    std::vector<std::vector<Tap>> x_taps(static_cast<std::size_t>(dst_w));
    for (int dx = 0; dx < dst_w; ++dx) {
        const float center = (static_cast<float>(dx) + 0.5f) * scale_x - 0.5f;
        const int left     = std::max(0, static_cast<int>(std::floor(center - support_x)));
        const int right    = std::min(src_w - 1, static_cast<int>(std::ceil(center + support_x)));
        auto& taps         = x_taps[static_cast<std::size_t>(dx)];
        float sum          = 0.0f;
        for (int sx = left; sx <= right; ++sx) {
            const float w = bicubic_weight((static_cast<float>(sx) - center) * inv_s_x);
            if (w != 0.0f) {
                taps.push_back({sx, w});
                sum += w;
            }
        }
        if (sum != 0.0f) {
            for (auto& t : taps) t.w /= sum;
        }
    }
    for (int sy = 0; sy < src_h; ++sy) {
        const std::uint8_t* srow = src + std::size_t(sy) * src_w * 3;
        float* trow              = tmp.data() + std::size_t(sy) * dst_w * 3;
        for (int dx = 0; dx < dst_w; ++dx) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (const auto& t : x_taps[static_cast<std::size_t>(dx)]) {
                const std::uint8_t* p = srow + t.idx * 3;
                r += t.w * static_cast<float>(p[0]);
                g += t.w * static_cast<float>(p[1]);
                b += t.w * static_cast<float>(p[2]);
            }
            trow[dx * 3 + 0] = r;
            trow[dx * 3 + 1] = g;
            trow[dx * 3 + 2] = b;
        }
    }

    // Vertical pass: dst_h x dst_w x 3
    std::vector<float> out(std::size_t(dst_h) * dst_w * 3, 0.0f);
    const float scale_y   = static_cast<float>(src_h) / static_cast<float>(dst_h);
    const float support_y = (scale_y > 1.0f) ? (2.0f * scale_y) : 2.0f;
    const float inv_s_y   = (scale_y > 1.0f) ? (1.0f / scale_y) : 1.0f;
    for (int dy = 0; dy < dst_h; ++dy) {
        const float center = (static_cast<float>(dy) + 0.5f) * scale_y - 0.5f;
        const int top      = std::max(0, static_cast<int>(std::floor(center - support_y)));
        const int bottom   = std::min(src_h - 1, static_cast<int>(std::ceil(center + support_y)));
        std::vector<Tap> taps;
        float sum = 0.0f;
        for (int sy = top; sy <= bottom; ++sy) {
            const float w = bicubic_weight((static_cast<float>(sy) - center) * inv_s_y);
            if (w != 0.0f) {
                taps.push_back({sy, w});
                sum += w;
            }
        }
        if (sum != 0.0f) {
            for (auto& t : taps) t.w /= sum;
        }
        float* orow = out.data() + std::size_t(dy) * dst_w * 3;
        for (const auto& t : taps) {
            const float* trow = tmp.data() + std::size_t(t.idx) * dst_w * 3;
            const std::size_t cols = std::size_t(dst_w) * 3;
            for (std::size_t i = 0; i < cols; ++i) orow[i] += t.w * trow[i];
        }
        const std::size_t cols = std::size_t(dst_w) * 3;
        for (std::size_t i = 0; i < cols; ++i) orow[i] = std::clamp(orow[i], 0.0f, 255.0f);
    }
    return out;
}

// Patchify `num_frames` (even, padded if needed) RGB float/uint8 frames [F][H][W][3] into Qwen4
// merge-block layout:
//   [grid_t, grid_h/2, grid_w/2, 2(mh), 2(mw), C=3, tp=2, 16(ph), 16(pw)] -> BF16 [N_patches, 1536]
// Normalization: IMAGENET_STANDARD_MEAN=[0.5,0.5,0.5], STD=[0.5,0.5,0.5] => v / 127.5f - 1.0f.
std::shared_ptr<std::vector<std::uint16_t>> patchify_rgb_float_frames(
    const std::vector<const float*>& frame_ptrs, int h_bar, int w_bar) {
    const std::int32_t nf     = static_cast<std::int32_t>(frame_ptrs.size());
    const std::int32_t grid_t = nf / kTemporalPatchSize;
    const std::int32_t grid_h = h_bar / kPatchSize;
    const std::int32_t grid_w = w_bar / kPatchSize;
    const std::int32_t bh_max = grid_h / kMergeSize;
    const std::int32_t bw_max = grid_w / kMergeSize;
    const std::size_t n_patches =
        static_cast<std::size_t>(grid_t) * grid_h * grid_w;
    constexpr std::size_t kPatchDim = 3 * kTemporalPatchSize * kPatchSize * kPatchSize;  // 1536

    auto out = std::make_shared<std::vector<std::uint16_t>>(n_patches * kPatchDim);
    std::uint16_t* dst = out->data();
    constexpr float kInvHalf255 = 1.0f / 127.5f;

    std::size_t p_idx = 0;
    for (std::int32_t gt = 0; gt < grid_t; ++gt) {
        const float* f0 = frame_ptrs[static_cast<std::size_t>(gt * 2)];
        const float* f1 = frame_ptrs[static_cast<std::size_t>(gt * 2 + 1)];
        for (std::int32_t bh = 0; bh < bh_max; ++bh) {
            for (std::int32_t bw = 0; bw < bw_max; ++bw) {
                for (std::int32_t mh = 0; mh < kMergeSize; ++mh) {
                    for (std::int32_t mw = 0; mw < kMergeSize; ++mw) {
                        const int y0       = (bh * kMergeSize + mh) * kPatchSize;
                        const int x0       = (bw * kMergeSize + mw) * kPatchSize;
                        std::uint16_t* row = dst + p_idx * kPatchDim;
                        for (int c = 0; c < 3; ++c) {
                            for (int tp = 0; tp < 2; ++tp) {
                                const float* fp = (tp == 0) ? f0 : f1;
                                std::uint16_t* sub = row + (c * 2 + tp) * (kPatchSize * kPatchSize);
                                for (int dy = 0; dy < kPatchSize; ++dy) {
                                    const float* srow = fp + std::size_t(y0 + dy) * w_bar * 3 + x0 * 3;
                                    for (int dx = 0; dx < kPatchSize; ++dx) {
                                        const float norm = srow[dx * 3 + c] * kInvHalf255 - 1.0f;
                                        sub[dy * kPatchSize + dx] = float_to_bf16_rn(norm);
                                    }
                                }
                            }
                        }
                        ++p_idx;
                    }
                }
            }
        }
    }
    return out;
}

std::shared_ptr<std::vector<std::uint16_t>> patchify_rgb8_frames(
    const std::uint8_t* raw_frames, std::int32_t num_frames, int h_bar, int w_bar) {
    const std::int32_t padded = (num_frames % 2 == 0) ? num_frames : (num_frames + 1);
    const std::int32_t grid_t = padded / kTemporalPatchSize;
    const std::int32_t grid_h = h_bar / kPatchSize;
    const std::int32_t grid_w = w_bar / kPatchSize;
    const std::int32_t bh_max = grid_h / kMergeSize;
    const std::int32_t bw_max = grid_w / kMergeSize;
    const std::size_t frame_bytes = std::size_t(h_bar) * w_bar * 3;
    const std::size_t n_patches   = static_cast<std::size_t>(grid_t) * grid_h * grid_w;
    constexpr std::size_t kPatchDim = 1536;

    // Precompute exact BF16 lookup table for uint8 0..255 -> (v / 127.5 - 1.0).
    std::uint16_t lut[256];
    for (int v = 0; v < 256; ++v) {
        lut[v] = float_to_bf16_rn(static_cast<float>(v) / 127.5f - 1.0f);
    }

    auto out           = std::make_shared<std::vector<std::uint16_t>>(n_patches * kPatchDim);
    std::uint16_t* dst = out->data();
    std::size_t p_idx  = 0;

    for (std::int32_t gt = 0; gt < grid_t; ++gt) {
        const std::int32_t idx0 = std::min(gt * 2, num_frames - 1);
        const std::int32_t idx1 = std::min(gt * 2 + 1, num_frames - 1);
        const std::uint8_t* f0  = raw_frames + std::size_t(idx0) * frame_bytes;
        const std::uint8_t* f1  = raw_frames + std::size_t(idx1) * frame_bytes;
        for (std::int32_t bh = 0; bh < bh_max; ++bh) {
            for (std::int32_t bw = 0; bw < bw_max; ++bw) {
                for (std::int32_t mh = 0; mh < kMergeSize; ++mh) {
                    for (std::int32_t mw = 0; mw < kMergeSize; ++mw) {
                        const int y0       = (bh * kMergeSize + mh) * kPatchSize;
                        const int x0       = (bw * kMergeSize + mw) * kPatchSize;
                        std::uint16_t* row = dst + p_idx * kPatchDim;
                        for (int c = 0; c < 3; ++c) {
                            for (int tp = 0; tp < 2; ++tp) {
                                const std::uint8_t* fp = (tp == 0) ? f0 : f1;
                                std::uint16_t* sub = row + (c * 2 + tp) * (kPatchSize * kPatchSize);
                                for (int dy = 0; dy < kPatchSize; ++dy) {
                                    const std::uint8_t* srow =
                                        fp + std::size_t(y0 + dy) * w_bar * 3 + x0 * 3;
                                    for (int dx = 0; dx < kPatchSize; ++dx) {
                                        sub[dy * kPatchSize + dx] = lut[srow[dx * 3 + c]];
                                    }
                                }
                            }
                        }
                        ++p_idx;
                    }
                }
            }
        }
    }
    return out;
}

// Decode a single image to RGB8 (stb_image first, ffmpeg fallback for WebP/AVIF/HEIC).
struct DecodedRgb8 {
    std::vector<std::uint8_t> rgb;
    int w = 0;
    int h = 0;
};

DecodedRgb8 decode_image_rgb8(const AcquiredBytes& src) {
    DecodedRgb8 out;
    int w = 0, h = 0, ch = 0;
    unsigned char* pixels = stbi_load_from_memory(
        src.bytes.data(), static_cast<int>(src.bytes.size()), &w, &h, &ch, 3);
    if (pixels != nullptr && w > 0 && h > 0) {
        out.w = w;
        out.h = h;
        out.rgb.assign(pixels, pixels + std::size_t(w) * h * 3);
        stbi_image_free(pixels);
        return out;
    }
    if (pixels != nullptr) stbi_image_free(pixels);

    // Fallback via ffmpeg/ffprobe for WebP, AVIF, HEIC, TIFF, etc.
    const std::string ffmpeg  = find_ffmpeg();
    const std::string ffprobe = find_ffprobe();
    if (ffmpeg.empty() || ffprobe.empty()) {
        media_error("unsupported image format (stb_image decode failed and ffmpeg not found)");
    }
    TempFile tmp;
    std::string path = src.local_path;
    if (path.empty()) {
        tmp = make_temp_file("qwengine_img", ".bin");
        std::ofstream f(tmp.path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(src.bytes.data()),
                static_cast<std::streamsize>(src.bytes.size()));
        path = tmp.path.string();
    }
    const auto probe = run_process_capture(
        {ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
         "-of", "csv=p=0:s=x", path},
        4096);
    if (probe.exit_code != 0 || probe.stdout_bytes.empty()) {
        media_error("failed to decode image via ffmpeg");
    }
    const std::string dims(probe.stdout_bytes.begin(), probe.stdout_bytes.end());
    int pw = 0, ph = 0;
    if (std::sscanf(dims.c_str(), "%dx%d", &pw, &ph) != 2 || pw <= 0 || ph <= 0) {
        media_error("failed to parse image dimensions from ffprobe");
    }
    const std::size_t need = std::size_t(pw) * ph * 3;
    const auto dec = run_process_capture(
        {ffmpeg, "-v", "error", "-i", path, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "pipe:1"},
        need + 4096);
    if (dec.exit_code != 0 || dec.stdout_bytes.size() < need) {
        media_error("ffmpeg image decode failed");
    }
    out.w   = pw;
    out.h   = ph;
    out.rgb = std::move(dec.stdout_bytes);
    out.rgb.resize(need);
    return out;
}

// Thread-safe LRU cache for preprocessed media (so multi-turn chats reuse images/videos + audio
// transcripts in <1 ms without re-running ffmpeg or Whisper).
struct MediaCacheKey {
    qwengine::MediaKind kind;
    std::uint64_t hash;
    std::int32_t fps_milli;
    bool operator==(const MediaCacheKey&) const = default;
};

struct MediaCacheKeyHash {
    std::size_t operator()(const MediaCacheKey& k) const noexcept {
        return static_cast<std::size_t>(k.hash ^ (static_cast<std::uint64_t>(k.kind) << 56) ^
                                        (static_cast<std::uint64_t>(k.fps_milli) << 24));
    }
};

class MediaCache {
public:
    std::optional<LoadedMedia> get(const MediaCacheKey& key) {
        std::lock_guard lock(mu_);
        auto it = index_.find(key);
        if (it == index_.end()) return std::nullopt;
        lru_.splice(lru_.begin(), lru_, it->second);
        return it->second->second;
    }

    void put(const MediaCacheKey& key, const LoadedMedia& val) {
        std::lock_guard lock(mu_);
        auto it = index_.find(key);
        if (it != index_.end()) {
            it->second->second = val;
            lru_.splice(lru_.begin(), lru_, it->second);
            return;
        }
        if (lru_.size() >= kMediaCacheEntries) {
            index_.erase(lru_.back().first);
            lru_.pop_back();
        }
        lru_.emplace_front(key, val);
        index_[key] = lru_.begin();
    }

private:
    std::mutex mu_;
    std::list<std::pair<MediaCacheKey, LoadedMedia>> lru_;
    std::unordered_map<MediaCacheKey, std::list<std::pair<MediaCacheKey, LoadedMedia>>::iterator,
                       MediaCacheKeyHash>
        index_;
};

MediaCache& media_cache() {
    static MediaCache cache;
    return cache;
}

struct VideoProbeInfo {
    int width       = 0;
    int height      = 0;
    double duration = 0.0;
    bool has_audio  = false;
};

VideoProbeInfo probe_video(const std::string& ffprobe, const std::string& path) {
    VideoProbeInfo info;
    // Video stream dimensions + container duration
    const auto vres = run_process_capture(
        {ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,duration:format=duration", "-of", "default=noprint_wrappers=1", path},
        16384);
    if (vres.exit_code != 0) media_error("ffprobe failed to inspect video stream");
    std::istringstream iss(std::string(vres.stdout_bytes.begin(), vres.stdout_bytes.end()));
    std::string line;
    double fmt_dur = 0.0;
    while (std::getline(iss, line)) {
        if (line.starts_with("width=")) info.width = std::atoi(line.c_str() + 6);
        else if (line.starts_with("height=")) info.height = std::atoi(line.c_str() + 7);
        else if (line.starts_with("duration=")) {
            const double d = std::atof(line.c_str() + 9);
            if (std::isfinite(d) && d > 0.0) {
                if (info.duration <= 0.0) info.duration = d;
                fmt_dur = d;
            }
        }
    }
    if (info.duration <= 0.0) info.duration = fmt_dur;
    if (info.width <= 0 || info.height <= 0) {
        media_error("ffprobe found no valid video stream in media");
    }

    // Check if an audio stream exists.
    const auto ares = run_process_capture(
        {ffprobe, "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_type",
         "-of", "csv=p=0", path},
        1024);
    if (ares.exit_code == 0 && !ares.stdout_bytes.empty()) {
        const std::string s(ares.stdout_bytes.begin(), ares.stdout_bytes.end());
        info.has_audio = (s.find("audio") != std::string::npos);
    }
    return info;
}

std::string maybe_transcribe_video_audio(const std::string& ffmpeg, const std::string& video_path) {
    if (!env_flag_enabled("QWENGINE_VIDEO_AUDIO", true)) return {};
    const std::string whisper = find_whisper_bin();
    if (whisper.empty()) return {};

    TempFile wav = make_temp_file("qwengine_aud", ".wav");
    const auto ext = run_process_capture(
        {ffmpeg, "-v", "error", "-y", "-i", video_path, "-vn", "-ac", "1", "-ar", "16000", "-t",
         "300", wav.path.string()},
        1024);
    if (ext.exit_code != 0) return {};
    std::error_code ec;
    if (std::filesystem::file_size(wav.path, ec) < 1024) return {};

    const auto tr = run_process_capture({whisper, wav.path.string()}, 256 * 1024);
    if (tr.exit_code != 0 || tr.stdout_bytes.empty()) return {};
    std::string text(tr.stdout_bytes.begin(), tr.stdout_bytes.end());
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) text.pop_back();
    return text;
}

}  // namespace

LoadedMedia load_image_media(std::string_view url) {
    const AcquiredBytes src = acquire_media_source(url);
    const MediaCacheKey key{qwengine::MediaKind::Image, src.hash, 0};
    if (auto hit = media_cache().get(key)) return *hit;

    const DecodedRgb8 img      = decode_image_rgb8(src);
    const std::int64_t min_pix = env_i64("QWENGINE_MIN_IMAGE_PIXELS", 65536);
    const std::int64_t max_pix = env_i64("QWENGINE_MAX_IMAGE_PIXELS", 1048576);  // 1024x1024 default (~1024 tokens)
    const auto [h_bar, w_bar]  = smart_resize(img.h, img.w, min_pix, max_pix);

    const std::vector<float> resized =
        resize_rgb8_bicubic(img.rgb.data(), img.w, img.h, w_bar, h_bar);
    // Static image duplicates the single frame along temporal_patch_size=2.
    std::vector<const float*> frames = {resized.data(), resized.data()};

    LoadedMedia out;
    out.item.kind         = qwengine::MediaKind::Image;
    out.item.patches_bf16 = patchify_rgb_float_frames(frames, h_bar, w_bar);
    out.item.grid_t       = 1;
    out.item.grid_h       = h_bar / kPatchSize;
    out.item.grid_w       = w_bar / kPatchSize;
    out.item.content_hash = src.hash;

    spdlog::info("image preprocessed {}x{} -> {}x{} (grid 1x{}x{}, {} vision tokens)", img.w, img.h,
                 w_bar, h_bar, out.item.grid_h, out.item.grid_w,
                 (out.item.grid_h * out.item.grid_w) / 4);
    media_cache().put(key, out);
    return out;
}

LoadedMedia load_video_media(std::string_view url, std::optional<double> fps_override) {
    const AcquiredBytes src = acquire_media_source(url);
    const double target_fps =
        (fps_override && *fps_override > 0.0) ? *fps_override : env_double("QWENGINE_VIDEO_FPS", 2.0);
    const MediaCacheKey key{qwengine::MediaKind::Video, src.hash,
                            static_cast<std::int32_t>(std::llround(target_fps * 1000.0))};
    if (auto hit = media_cache().get(key)) return *hit;

    const std::string ffmpeg  = find_ffmpeg();
    const std::string ffprobe = find_ffprobe();
    if (ffmpeg.empty() || ffprobe.empty()) {
        media_error("video decoding requires ffmpeg/ffprobe on the server");
    }

    TempFile tmp;
    std::string path = src.local_path;
    if (path.empty()) {
        tmp = make_temp_file("qwengine_vid", ".mp4");
        std::ofstream f(tmp.path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(src.bytes.data()),
                static_cast<std::streamsize>(src.bytes.size()));
        path = tmp.path.string();
    }

    const VideoProbeInfo info  = probe_video(ffprobe, path);
    const std::int32_t max_fr  = static_cast<std::int32_t>(env_i64("QWENGINE_MAX_VIDEO_FRAMES", 48));
    const std::int32_t min_fr  = 4;
    double sample_fps          = target_fps;
    if (info.duration > 0.0) {
        const double raw_frames = info.duration * target_fps;
        if (raw_frames > max_fr) {
            sample_fps = static_cast<double>(max_fr) / info.duration;
        } else if (raw_frames < min_fr) {
            sample_fps = std::min(30.0, static_cast<double>(min_fr) / info.duration);
        }
    }

    const std::int64_t min_pix = env_i64("QWENGINE_MIN_VIDEO_PIXELS", 65536);
    const std::int64_t max_pix = env_i64("QWENGINE_MAX_VIDEO_FRAME_PIXELS", 262144);  // 512x512 (~256 tok/slice)
    const auto [h_bar, w_bar]  = smart_resize(info.height, info.width, min_pix, max_pix);

    char vf_buf[256];
    std::snprintf(vf_buf, sizeof(vf_buf), "fps=%.6f,scale=%d:%d:flags=bicubic", sample_fps, w_bar,
                  h_bar);
    const std::size_t frame_bytes = std::size_t(h_bar) * w_bar * 3;
    const std::size_t max_raw     = frame_bytes * static_cast<std::size_t>(max_fr);

    const auto dec = run_process_capture(
        {ffmpeg, "-v", "error", "-i", path, "-vf", vf_buf, "-frames:v", std::to_string(max_fr),
         "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"},
        max_raw);
    if (dec.exit_code != 0 || dec.stdout_bytes.size() < frame_bytes) {
        media_error("ffmpeg failed to decode video frames");
    }

    const std::int32_t num_frames =
        static_cast<std::int32_t>(dec.stdout_bytes.size() / frame_bytes);
    const std::int32_t padded_frames = (num_frames % 2 == 0) ? num_frames : (num_frames + 1);
    const std::int32_t grid_t        = padded_frames / kTemporalPatchSize;

    LoadedMedia out;
    out.item.kind         = qwengine::MediaKind::Video;
    out.item.patches_bf16 = patchify_rgb8_frames(dec.stdout_bytes.data(), num_frames, h_bar, w_bar);
    out.item.grid_t       = grid_t;
    out.item.grid_h       = h_bar / kPatchSize;
    out.item.grid_w       = w_bar / kPatchSize;
    out.item.content_hash = src.hash;
    out.item.frame_timestamps.resize(static_cast<std::size_t>(grid_t));
    for (std::int32_t f = 0; f < grid_t; ++f) {
        const double t0 = static_cast<double>(std::min(2 * f, num_frames - 1)) / sample_fps;
        const double t1 = static_cast<double>(std::min(2 * f + 1, num_frames - 1)) / sample_fps;
        out.item.frame_timestamps[static_cast<std::size_t>(f)] =
            static_cast<float>((t0 + t1) * 0.5);
    }

    if (info.has_audio) {
        out.audio_transcript = maybe_transcribe_video_audio(ffmpeg, path);
    }

    const std::int32_t vis_tokens = grid_t * (out.item.grid_h / 2) * (out.item.grid_w / 2);
    spdlog::info(
        "video preprocessed {}x{} ({:.1f}s) -> {} frames @ {:.2f}fps, {}x{} (grid {}x{}x{}, {} vision tokens, audio={})",
        info.width, info.height, info.duration, num_frames, sample_fps, w_bar, h_bar, grid_t,
        out.item.grid_h, out.item.grid_w, vis_tokens,
        out.audio_transcript.empty() ? "none" : (std::to_string(out.audio_transcript.size()) + "B"));
    media_cache().put(key, out);
    return out;
}

LoadedMedia load_video_frames_media(const std::vector<std::string>& frame_urls, double fps) {
    if (frame_urls.empty()) media_error("video frame list cannot be empty");
    if (fps <= 0.0) fps = 2.0;

    std::uint64_t combined_hash = 14695981039346656037ULL;
    std::vector<DecodedRgb8> decoded;
    decoded.reserve(frame_urls.size());
    for (const auto& u : frame_urls) {
        const AcquiredBytes src = acquire_media_source(u);
        combined_hash           = fnv1a_64(&src.hash, sizeof(src.hash), combined_hash);
        decoded.push_back(decode_image_rgb8(src));
    }

    const MediaCacheKey key{qwengine::MediaKind::Video, combined_hash,
                            static_cast<std::int32_t>(std::llround(fps * 1000.0))};
    if (auto hit = media_cache().get(key)) return *hit;

    const std::int64_t min_pix = env_i64("QWENGINE_MIN_VIDEO_PIXELS", 65536);
    const std::int64_t max_pix = env_i64("QWENGINE_MAX_VIDEO_FRAME_PIXELS", 262144);
    const auto [h_bar, w_bar]  = smart_resize(decoded[0].h, decoded[0].w, min_pix, max_pix);

    std::vector<std::vector<float>> resized;
    resized.reserve(decoded.size() + 1);
    for (const auto& d : decoded) {
        resized.push_back(resize_rgb8_bicubic(d.rgb.data(), d.w, d.h, w_bar, h_bar));
    }
    if (resized.size() % 2 != 0) resized.push_back(resized.back());

    std::vector<const float*> ptrs;
    ptrs.reserve(resized.size());
    for (const auto& r : resized) ptrs.push_back(r.data());

    const std::int32_t num_orig = static_cast<std::int32_t>(decoded.size());
    const std::int32_t grid_t   = static_cast<std::int32_t>(resized.size()) / kTemporalPatchSize;

    LoadedMedia out;
    out.item.kind         = qwengine::MediaKind::Video;
    out.item.patches_bf16 = patchify_rgb_float_frames(ptrs, h_bar, w_bar);
    out.item.grid_t       = grid_t;
    out.item.grid_h       = h_bar / kPatchSize;
    out.item.grid_w       = w_bar / kPatchSize;
    out.item.content_hash = combined_hash;
    out.item.frame_timestamps.resize(static_cast<std::size_t>(grid_t));
    for (std::int32_t f = 0; f < grid_t; ++f) {
        const double t0 = static_cast<double>(std::min(2 * f, num_orig - 1)) / fps;
        const double t1 = static_cast<double>(std::min(2 * f + 1, num_orig - 1)) / fps;
        out.item.frame_timestamps[static_cast<std::size_t>(f)] =
            static_cast<float>((t0 + t1) * 0.5);
    }
    media_cache().put(key, out);
    return out;
}

}  // namespace qwengine::serve
