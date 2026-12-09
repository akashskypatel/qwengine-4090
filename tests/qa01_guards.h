// QA01: shared subcase dispatch and fail-closed FINAL_LIVE guard for test
// executables (tests/qa01_guards.h).
//
// Purpose (QA01-V00 / review requirement 1):
// - Mixed suites expose independently selectable subcases (--subcase NAME,
//   --list-subcases) so model-free subcases can run during PRE-LIVE while
//   model-backed subcases stay DEFERRED-LIVE until QA04.
// - Real model artifacts (checkpoints, drafters, adapters, vision/audio
//   weights, model-repo fixture directories) are loaded ONLY when both:
//     1. QWENGINE_ALLOW_FINAL_LIVE=1 is set (the FINAL_LIVE allow flag), AND
//     2. an explicit artifact-path environment variable is provided.
//   An artifact path provided WITHOUT the allow flag is refused with a
//   nonzero exit before any file is opened (fail-closed). This is the
//   negative guard: even a misconfigured or hostile model path cannot load
//   real weights during pre-live qualification.
// - The pre-live runner (tests/qa01_pre_live.sh) additionally unsets every
//   model env var before running PRE_LIVE tests (env hygiene).
//
// No developer absolute paths are permitted in test code: fixture/artifact
// locations come only from the explicit env vars named below.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace qa01 {

enum class Phase { kPreLive, kFinalLive };

struct Subcase {
    const char* name;
    Phase phase;
    const char* description;
};

inline bool env_set(const char* name, std::string* out) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return false;
    if (out != nullptr) *out = v;
    return true;
}

inline bool final_live_allow_flag_set() {
    const char* v = std::getenv("QWENGINE_ALLOW_FINAL_LIVE");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

// Parses "--subcase NAME", "--list-subcases" and "--help" from argv against
// the given table. Returns the selected subcase name, or an empty string for
// the default dispatch (run every kPreLive subcase; FINAL_LIVE subcases still
// pass through gate_final_live and are reported DEFERRED-LIVE). Unknown
// subcases or malformed usage print a diagnostic and exit 1.
inline std::string select_subcase(int argc, char** argv, const std::vector<Subcase>& table) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            std::printf("usage: %s [--subcase NAME | --list-subcases]\n", argv[0]);
            std::printf("subcases (no --subcase: run all PRE_LIVE subcases; FINAL_LIVE ones are gated):\n");
            for (const auto& sc : table) {
                std::printf("  %-22s %-11s %s\n", sc.name,
                            sc.phase == Phase::kPreLive ? "PRE_LIVE" : "FINAL_LIVE", sc.description);
            }
            std::printf("FINAL_LIVE subcases require QWENGINE_ALLOW_FINAL_LIVE=1 plus their explicit\n"
                        "artifact env var; a path without the allow flag is refused (fail-closed).\n");
            std::exit(0);
        }
        if (arg == "--list-subcases") {
            for (const auto& sc : table) {
                std::printf("%s\t%s\t%s\n", sc.name,
                            sc.phase == Phase::kPreLive ? "PRE_LIVE" : "FINAL_LIVE", sc.description);
            }
            std::exit(0);
        }
        if (arg == "--subcase") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "FAIL: --subcase requires a NAME (see --help)\n");
                std::exit(1);
            }
            const std::string name = argv[++i];
            for (const auto& sc : table) {
                if (name == sc.name) return name;
            }
            std::fprintf(stderr, "FAIL: unknown subcase '%s'; known subcases:", name.c_str());
            for (const auto& sc : table) std::fprintf(stderr, " %s", sc.name);
            std::fprintf(stderr, "\n");
            std::exit(1);
        }
        std::fprintf(stderr, "FAIL: unrecognized argument '%s' (see --help)\n", arg.c_str());
        std::exit(1);
    }
    return std::string();  // default dispatch
}

// Gate for a FINAL_LIVE subcase that loads a real model artifact.
// artifact_env names the env var carrying the explicit artifact path.
//   allow flag set + path provided -> returns the path (caller may proceed)
//   no path provided               -> prints an explicit DEFERRED-LIVE skip, returns ""
//   path provided, no allow flag   -> prints a FAIL refusal and exits 1 (fail-closed:
//                                     the path is refused BEFORE any file is opened)
inline std::string gate_final_live(const char* subcase, const char* artifact_env) {
    std::string path;
    const bool provided = env_set(artifact_env, &path);
    if (provided && !final_live_allow_flag_set()) {
        std::fprintf(stderr,
                     "FAIL(guard): %s — %s=%s was provided without QWENGINE_ALLOW_FINAL_LIVE=1; "
                     "refusing to open the real model artifact (fail-closed; FINAL_LIVE only after QA04).\n",
                     subcase, artifact_env, path.c_str());
        std::exit(1);
    }
    if (!provided || !final_live_allow_flag_set()) {
        std::printf("SKIP(DEFERRED-LIVE): %s — %s (real artifacts load only in FINAL_LIVE after QA04 "
                    "with QWENGINE_ALLOW_FINAL_LIVE=1)\n",
                    subcase, provided ? "FINAL_LIVE allow flag not set"
                                      : "no artifact path requested via the explicit env var");
        return std::string();
    }
    return path;
}

// Fixture gate for a PRE_LIVE subcase whose fixture may be absent on a host
// (e.g. golden tensors). fixture_env names the env var carrying the fixture
// path. There is NO fallback path: an unset env var is a visible skip, a set
// path that does not exist is a hard failure (fail-closed, so a stale or
// wrong fixture path can never masquerade as "not applicable").
//   unset        -> prints an explicit fixture skip, returns ""
//   set, missing -> prints a FAIL diagnostic and exits 1
//   set, exists  -> returns the path (format validation belongs to the caller)
inline std::string gate_fixture(const char* subcase, const char* fixture_env) {
    std::string path;
    if (!env_set(fixture_env, &path)) {
        std::printf("SKIP(fixture): %s — %s not provided; fixture unavailable on this host "
                    "(explicit, recorded; no hardcoded fallback path)\n",
                    subcase, fixture_env);
        return std::string();
    }
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        std::fprintf(stderr, "FAIL(fixture): %s — %s=%s does not exist or is not readable\n",
                     subcase, fixture_env, path.c_str());
        std::exit(1);
    }
    std::fclose(f);
    return path;
}

}  // namespace qa01
