// QA01-R01C-B1 (C-08 / C-10b / finding B2-C02): bounded regular-file input
// for fixture reads.
//
// WHY THIS EXISTS: the pre-B1 fixture parsers stat'ed the path, then opened
// it with std::ifstream — two independent path lookups. That design
//   * BLOCKS on a FIFO (ifstream open waits for a writer — an unbounded
//     hang, not a bounded rejection),
//   * ACCEPTS a directory as "openable" on some platforms,
//   * does not bind the stat'ed size to the bytes actually consumed (a file
//     replaced or grown between the two lookups desynchronizes size and
//     payload), and
//   * checks the size cap via a separate stat call.
//
// The contract implemented here (fail-closed, bounded):
//   1. open(O_RDONLY | O_NONBLOCK | O_CLOEXEC) — a FIFO/device NEVER blocks
//      this probe (O_NONBLOCK returns immediately; the type check rejects).
//   2. fstat ON THE SAME FD — S_ISREG required; a directory, FIFO, device or
//      symlink-to-nonregular is rejected before any payload is read.
//   3. Size cap checked from that fstat BEFORE any read (a cap+1 sparse file
//      is rejected without being read).
//   4. Exact-size read loop on the SAME fd — the consumed bytes are bound to
//      the stat'ed size by construction (stat/read desynchronization is
//      structurally impossible: one file description). A short read is a
//      truncated fixture.
//   5. Post-read fstat re-check on the same fd — the file must still be a
//      regular file of the SAME size (growth/replacement under the reader is
//      rejected; the consumed bytes are exactly the verified immutable copy).
//
// Windows (dev-only; the certification host is Linux): no FIFO hazard exists,
// so the portable std::filesystem regular-file check + a bounded read with a
// post-read size re-check provides the same contract; the stat-then-open
// window is a documented dev-only limitation (the certification path is the
// POSIX one-fd design above).
//
// Std-only; no model file is ever opened through this header (fixture inputs
// only; QA04 freeze).

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <filesystem>
#include <fstream>
#include <system_error>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <cerrno>
#include <cstdio>

namespace qa01 {

struct BoundedFileRead {
    bool ok = false;
    std::string error;                  // non-empty iff !ok (explicit diagnostic)
    std::vector<std::uint8_t> bytes;    // populated iff ok (exactly `size` bytes)
    std::uintmax_t size = 0;            // the fstat size bound to the read bytes
};

// Reads the file at `path` as a bounded regular file. Every rejection class
// (missing, unreadable, would-block/FIFO, non-regular, oversized, truncated,
// changed-during-read) returns ok=false with an explicit diagnostic — the
// caller NEVER receives a partially validated buffer.
inline BoundedFileRead read_bounded_regular_file(const std::string& path,
                                                 std::uintmax_t max_bytes) {
    BoundedFileRead r;
#if defined(_WIN32)
    // Windows (dev-only; the certification host is Linux, where the single-fd
    // discipline below applies): no FIFO hazard exists, so the portable
    // std::filesystem regular-file check + a bounded ifstream read with a
    // post-read size re-check provide the same contract (regular file only,
    // cap BEFORE the read, consumed bytes bound to the stat'ed size,
    // growth/replacement rejected). The stat-then-open window is a documented
    // dev-only limitation; the certification path is the POSIX one-fd design.
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec) || ec) {
        r.error = "not a regular file (directory/FIFO/device rejected before any "
                  "payload read): " + path;
        return r;
    }
    const std::uintmax_t size = std::filesystem::file_size(path, ec);
    if (ec) {
        r.error = "cannot stat: " + path;
        return r;
    }
    if (size > max_bytes) {
        r.error = "oversized: " + std::to_string(size) + " bytes exceeds the " +
                  std::to_string(max_bytes) + " byte documented cap (checked BEFORE "
                  "any read; bounded memory): " + path;
        return r;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        r.error = "cannot open (missing, unreadable): " + path;
        return r;
    }
    r.size = size;
    r.bytes.resize(static_cast<size_t>(size));
    if (size > 0 &&
        !f.read(reinterpret_cast<char*>(r.bytes.data()),
                static_cast<std::streamsize>(size))) {
        r.error = "truncated: read fewer than the " + std::to_string(size) +
                  " stat'ed bytes (the consumed bytes must equal the bound size "
                  "exactly): " + path;
        return r;
    }
    f.close();
    const std::uintmax_t size2 = std::filesystem::file_size(path, ec);
    std::error_code ec2;
    if (ec || ec2 || size2 != size || !std::filesystem::is_regular_file(path, ec2)) {
        r.error = "file changed during read (growth/replacement detected; the consumed "
                  "bytes are no longer bound to a verified immutable copy): " + path;
        return r;
    }
    r.ok = true;
    return r;
#else
    // O_NONBLOCK: a FIFO or device NEVER blocks this probe — the subsequent
    // S_ISREG check rejects it immediately (bounded, no hang).
    const int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        r.error = "cannot open (missing, unreadable or a would-block device — a FIFO "
                  "never blocks this probe): " + path + " (" + std::to_string(errno) + ")";
        return r;
    }
    struct stat st;
    if (::fstat(fd, &st) != 0) {
        const int err = errno;
        ::close(fd);
        r.error = "cannot fstat: " + path + " (" + std::to_string(err) + ")";
        return r;
    }
    if (!S_ISREG(st.st_mode)) {
        ::close(fd);
        r.error = "not a regular file (directory/FIFO/device/symlink-to-nonregular "
                  "rejected before any payload read): " + path;
        return r;
    }
    if (static_cast<std::uintmax_t>(st.st_size) > max_bytes) {
        ::close(fd);
        r.error = "oversized: " + std::to_string(static_cast<unsigned long long>(st.st_size)) +
                  " bytes exceeds the " + std::to_string(max_bytes) +
                  " byte documented cap (checked BEFORE any read; bounded memory): " + path;
        return r;
    }
    r.size = static_cast<std::uintmax_t>(st.st_size);
    r.bytes.resize(static_cast<size_t>(r.size));
    std::uintmax_t got = 0;
    while (got < r.size) {
        const ssize_t n = ::read(fd, r.bytes.data() + got,
                                 static_cast<size_t>(r.size - got));
        if (n < 0) {
            const int err = errno;
            if (err == EINTR) continue;
            ::close(fd);
            r.error = "read error: " + path + " (" + std::to_string(err) + ")";
            return r;
        }
        if (n == 0) break;  // EOF: short read => truncated
        got += static_cast<std::uintmax_t>(n);
    }
    if (got != r.size) {
        ::close(fd);
        r.error = "truncated: read " + std::to_string(static_cast<unsigned long long>(got)) +
                  " of " + std::to_string(static_cast<unsigned long long>(r.size)) +
                  " stat'ed bytes (the consumed bytes must equal the bound size exactly): " +
                  path;
        return r;
    }
    // Post-read re-check on the SAME fd: growth/replacement under the reader
    // is rejected (the consumed bytes are exactly the verified copy).
    struct stat st2;
    if (::fstat(fd, &st2) != 0 || !S_ISREG(st2.st_mode) ||
        static_cast<std::uintmax_t>(st2.st_size) != r.size) {
        ::close(fd);
        r.error = "file changed during read (growth/replacement detected; the consumed "
                  "bytes are no longer bound to a verified immutable copy): " + path;
        return r;
    }
    ::close(fd);
    r.ok = true;
    return r;
#endif
}

// Existence/type/readability probe WITHOUT reading the payload (the fixture
// gate's bounded check: a missing mandatory fixture is an explicit failure,
// never a silent pass, and a FIFO/directory must never block or pass).
struct BoundedFileProbe {
    bool ok = false;
    std::string error;  // non-empty iff !ok
};

inline BoundedFileProbe probe_bounded_regular_file(const std::string& path) {
    BoundedFileProbe p;
#if defined(_WIN32)
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) {
        p.error = "does not exist or is not readable: " + path;
        return p;
    }
    if (!std::filesystem::is_regular_file(path, ec) || ec) {
        p.error = "is not a regular file (directory/FIFO/device rejected): " + path;
        return p;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        p.error = "does not exist or is not readable (open failed): " + path;
        return p;
    }
    p.ok = true;
    return p;
#else
    const int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        // A FIFO never blocks this probe (O_NONBLOCK): it is rejected by the
        // S_ISREG check below, never waited on.
        p.error = "does not exist or is not readable (" + std::to_string(errno) + ")";
        return p;
    }
    struct stat st;
    if (::fstat(fd, &st) != 0) {
        const int err = errno;
        ::close(fd);
        p.error = "does not exist or is not readable (fstat failed: " +
                  std::to_string(err) + ")";
        return p;
    }
    const bool regular = S_ISREG(st.st_mode);
    ::close(fd);
    if (!regular) {
        p.error = "is not a regular file (directory/FIFO/device/symlink-to-nonregular "
                  "rejected): " + path;
        return p;
    }
    p.ok = true;
    return p;
#endif
}

}  // namespace qa01
