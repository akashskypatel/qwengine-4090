#pragma once

// Multimodal media acquisition & preprocessing for Qwen4-35B-A3B:
//   - Images (PNG/JPEG/BMP/GIF/TGA via stb_image + WebP/HEIC/AVIF fallback via ffmpeg)
//   - Videos (MP4/MOV/WebM/MKV/AVI/GIF via ffmpeg pipe -> bicubic smart_resize -> 3D patchify)
//   - Optional CPU-only Whisper audio transcription for videos with speech tracks
//   - Thread-safe in-memory LRU cache keyed by content hash so multi-turn stateless API calls
//     skip repeated decoding/transcription.

#include <qwengine/types.h>

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace qwengine::serve {

struct LoadedMedia {
    qwengine::MediaItem item;
    // Optional timestamped Whisper audio transcript for videos with a speech track.
    std::string audio_transcript;
};

// Loads and preprocesses a single image from a data: URI, file:// URI, local path, or http(s) URL.
LoadedMedia load_image_media(std::string_view url);

// Loads and preprocesses a video (mp4/mov/webm/mkv/...) from a data: URI, file:// URI, local path,
// or http(s) URL. Optional `fps_override` overrides the default adaptive sampling rate (2.0 FPS).
LoadedMedia load_video_media(std::string_view url, std::optional<double> fps_override = std::nullopt);

// Loads a video provided explicitly as an ordered list of frame image URLs / data URIs.
LoadedMedia load_video_frames_media(const std::vector<std::string>& frame_urls,
                                    double fps = 2.0);

}  // namespace qwengine::serve
