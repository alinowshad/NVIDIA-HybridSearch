#pragma once

#ifndef NAVIX_STEP
#define NAVIX_STEP 0
#endif
#ifndef NAVIX_PACKED11_TAG_SIG
#define NAVIX_PACKED11_TAG_SIG 0
#endif
#ifndef NAVIX_INLINE_DISTANCE
#define NAVIX_INLINE_DISTANCE 0
#endif
#ifndef NAVIX_FAST_SORT_32
#define NAVIX_FAST_SORT_32 0
#endif
#ifndef NAVIX_L1_VECTOR_LOADS
#define NAVIX_L1_VECTOR_LOADS 0
#endif

#include "generic_predicate.cuh"
#include "bridge_position_masks.cuh"
#include "build_bridge_position_masks.hpp"
#include "build_bridge_empty_rows.hpp"
#ifndef NAVIX_BRIDGE_POSITION_MASKS
#define NAVIX_BRIDGE_POSITION_MASKS 0
#endif
#include <cuda_runtime.h>
#include <link.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace g0_guided_seeds_host {

namespace fs = std::filesystem;

inline constexpr uint8_t kExpectedGpu3Uuid[16] = {
    0x8f, 0xab, 0x91, 0xef, 0xa6, 0x10, 0x49, 0x4a,
    0x08, 0xd8, 0xaf, 0x6b, 0xa5, 0xbb, 0xe7, 0x03,
};

inline constexpr uint32_t kNumClusters = 256u;
inline constexpr uint32_t kDim = 128u;
inline constexpr uint32_t kNumTags = 50u;
inline constexpr uint32_t kGuidedSeedStride = 32u;
inline constexpr uint32_t kWordsPerTag = (1000000u + 31u) / 32u;  // 31250
inline constexpr uint32_t kMissingSeedId = 0xFFFFFFFFu;

inline bool contains_journal_ci(const std::string& s) {
  std::string lower;
  lower.reserve(s.size());
  for (unsigned char ch : s) {
    lower.push_back(static_cast<char>(std::tolower(ch)));
  }
  return lower.find("journal") != std::string::npos;
}

inline void assert_no_journal_path(const fs::path& p, const char* label) {
  if (contains_journal_ci(p.string())) {
    throw std::runtime_error(std::string("Forbidden path matching *Journal* in ") + label + ": " + p.string());
  }
}

inline std::string json_escape(const std::string& raw) {
  std::ostringstream oss;
  for (unsigned char ch : raw) {
    switch (ch) {
      case '\\': oss << "\\\\"; break;
      case '"': oss << "\\\""; break;
      case '\b': oss << "\\b"; break;
      case '\f': oss << "\\f"; break;
      case '\n': oss << "\\n"; break;
      case '\r': oss << "\\r"; break;
      case '\t': oss << "\\t"; break;
      default:
        if (ch < 0x20) {
          oss << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<unsigned>(ch) << std::dec;
        } else {
          oss << static_cast<char>(ch);
        }
        break;
    }
  }
  return oss.str();
}

inline std::string utc_now_iso() {
  const auto now = std::chrono::system_clock::now();
  const auto secs = std::chrono::time_point_cast<std::chrono::seconds>(now);
  const auto micros = std::chrono::duration_cast<std::chrono::microseconds>(now - secs).count();
  std::time_t tt = std::chrono::system_clock::to_time_t(secs);
  std::tm tm_utc{};
  gmtime_r(&tt, &tm_utc);
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02d.%06ld+00:00",
                tm_utc.tm_year + 1900, tm_utc.tm_mon + 1, tm_utc.tm_mday,
                tm_utc.tm_hour, tm_utc.tm_min, tm_utc.tm_sec, static_cast<long>(micros));
  return std::string(buf);
}

inline std::string format_uuid(const uint8_t bytes[16]) {
  std::ostringstream oss;
  oss << "GPU-" << std::hex << std::setfill('0');
  for (int i = 0; i < 16; ++i) {
    if (i == 4 || i == 6 || i == 8 || i == 10) oss << '-';
    oss << std::setw(2) << static_cast<unsigned>(bytes[i]);
  }
  return oss.str();
}

// Standalone FIPS 180-4 SHA-256 for loaded libraries and output verification.
class Sha256Hasher {
 public:
  Sha256Hasher() {
    state_ = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
  }

  void update(const uint8_t* data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
      buf_[buf_len_++] = data[i];
      if (buf_len_ == 64) {
        transform(buf_.data());
        bit_len_ += 512ULL;
        buf_len_ = 0;
      }
    }
  }

  std::string finalize_hex() {
    uint64_t total_bits = bit_len_ + static_cast<uint64_t>(buf_len_) * 8ULL;
    buf_[buf_len_++] = 0x80u;
    if (buf_len_ > 56) {
      while (buf_len_ < 64) buf_[buf_len_++] = 0u;
      transform(buf_.data());
      buf_len_ = 0;
    }
    while (buf_len_ < 56) buf_[buf_len_++] = 0u;
    for (int i = 0; i < 8; ++i) {
      buf_[56 + i] = static_cast<uint8_t>((total_bits >> ((7 - i) * 8)) & 0xFFu);
    }
    transform(buf_.data());
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (uint32_t w : state_) {
      oss << std::setw(8) << w;
    }
    return oss.str();
  }

 private:
  static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

  void transform(const uint8_t block[64]) {
    static constexpr uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (uint32_t(block[i * 4]) << 24) | (uint32_t(block[i * 4 + 1]) << 16) |
             (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
    uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      uint32_t ch = (e & f) ^ ((~e) & g);
      uint32_t temp1 = h + S1 + ch + k[i] + w[i];
      uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t temp2 = S0 + maj;
      h = g; g = f; f = e; e = d + temp1;
      d = c; c = b; b = a; a = temp1 + temp2;
    }
    state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
    state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
  }

  std::array<uint32_t, 8> state_{};
  std::array<uint8_t, 64> buf_{};
  size_t buf_len_ = 0;
  uint64_t bit_len_ = 0;
};

struct FileDigest {
  std::string path;
  uint64_t size_bytes = 0;
  std::string sha256;
};

inline FileDigest hash_file(const fs::path& p) {
  assert_no_journal_path(p, "hash_file");
  std::ifstream in(p, std::ios::binary);
  if (!in) throw std::runtime_error("Unable to open file for SHA-256: " + p.string());
  Sha256Hasher hasher;
  std::vector<uint8_t> buf(65536);
  uint64_t total = 0;
  while (in.good()) {
    in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    std::streamsize n = in.gcount();
    if (n > 0) {
      hasher.update(buf.data(), static_cast<size_t>(n));
      total += static_cast<uint64_t>(n);
    }
  }
  if (in.bad()) throw std::runtime_error("I/O error reading file for SHA-256: " + p.string());
  return FileDigest{p.string(), total, hasher.finalize_hex()};
}

inline FileDigest capture_running_executable_digest() {
  char exe_buf[4096];
  ssize_t n = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
  if (n <= 0 || n >= static_cast<ssize_t>(sizeof(exe_buf))) {
    throw std::runtime_error("Failed to read /proc/self/exe for running executable identity");
  }
  exe_buf[n] = '\0';
  return hash_file(fs::path(std::string(exe_buf)));
}

inline fs::path normalize_output_dir_path(const fs::path& p) {
  std::string s = p.lexically_normal().string();
  while (s.size() > 1 && s.back() == '/') {
    s.pop_back();
  }
  return fs::path(s);
}

inline void assert_output_dir_not_present(const fs::path& target) {
  const fs::path norm = normalize_output_dir_path(target);
  const std::string fname = norm.filename().string();
  if (norm.empty() || norm == "/" || fname == "." || fname == "..") {
    throw std::runtime_error("Invalid --output directory path: " + target.string());
  }
  std::error_code ec;
  const auto st = fs::symlink_status(norm, ec);
  if (ec && ec != std::errc::no_such_file_or_directory) {
    throw std::runtime_error("Unable to inspect --output path " + norm.string() + ": " + ec.message());
  }
  if (st.type() != fs::file_type::not_found) {
    throw std::runtime_error("Output directory already exists (exclusive output required): " + norm.string());
  }
}

inline void claim_exclusive_output_directory(const fs::path& target) {
  const fs::path norm = normalize_output_dir_path(target);
  assert_output_dir_not_present(norm);
  const fs::path parent = norm.parent_path();
  if (!parent.empty()) {
    std::error_code ec;
    fs::create_directories(parent, ec);
    if (ec) {
      throw std::runtime_error("Failed to create parent directories for --output " + norm.string() + ": " + ec.message());
    }
  }
  if (::mkdir(norm.c_str(), 0755) != 0) {
    const int err = errno;
    if (err == EEXIST) {
      throw std::runtime_error("Output directory already exists (exclusive output required): " + norm.string());
    }
    throw std::runtime_error("Failed to create exclusive output directory " + norm.string() + ": " + std::strerror(err));
  }
}

// Minimal strict JSON parser for binding completed build provenance on host startup.
struct JsonValue {
  enum class Kind { Null, Bool, Number, String, Array, Object };
  Kind kind = Kind::Null;
  bool bool_val = false;
  std::string str_val;
  std::vector<JsonValue> arr_val;
  std::vector<std::pair<std::string, JsonValue>> obj_val;

  const JsonValue* find(const std::string& key) const {
    if (kind != Kind::Object) return nullptr;
    for (const auto& kv : obj_val) {
      if (kv.first == key) return &kv.second;
    }
    return nullptr;
  }

  const JsonValue& req(const std::string& key, const char* ctx = "object") const {
    if (kind != Kind::Object) {
      throw std::runtime_error(std::string("Expected JSON object in ") + ctx + " when looking up " + key);
    }
    const JsonValue* p = find(key);
    if (p == nullptr) {
      throw std::runtime_error(std::string("Missing required JSON key '") + key + "' in " + ctx);
    }
    return *p;
  }

  const std::string& as_str(const char* ctx) const {
    if (kind != Kind::String) throw std::runtime_error(std::string("Expected JSON string for ") + ctx);
    return str_val;
  }

  bool as_bool(const char* ctx) const {
    if (kind != Kind::Bool) throw std::runtime_error(std::string("Expected JSON bool for ") + ctx);
    return bool_val;
  }

  uint64_t as_u64(const char* ctx) const {
    if (kind != Kind::Number || str_val.empty()) {
      throw std::runtime_error(std::string("Expected JSON integer for ") + ctx);
    }
    for (unsigned char ch : str_val) {
      if (!std::isdigit(ch)) {
        throw std::runtime_error(std::string("Expected non-negative integer for ") + ctx + ": " + str_val);
      }
    }
    errno = 0;
    char* endptr = nullptr;
    unsigned long long v = std::strtoull(str_val.c_str(), &endptr, 10);
    if (errno == ERANGE || endptr != str_val.c_str() + str_val.size()) {
      throw std::runtime_error(std::string("Out-of-range integer for ") + ctx + ": " + str_val);
    }
    return static_cast<uint64_t>(v);
  }

  const std::vector<std::pair<std::string, JsonValue>>& as_obj(const char* ctx) const {
    if (kind != Kind::Object) throw std::runtime_error(std::string("Expected JSON object for ") + ctx);
    return obj_val;
  }

  const std::vector<JsonValue>& as_arr(const char* ctx) const {
    if (kind != Kind::Array) throw std::runtime_error(std::string("Expected JSON array for ") + ctx);
    return arr_val;
  }
};

class MiniJsonParser {
 public:
  explicit MiniJsonParser(const std::string& src) : s_(src), pos_(0) {}

  JsonValue parse_root() {
    skip_ws();
    JsonValue v = parse_val(0);
    skip_ws();
    if (pos_ != s_.size()) {
      throw std::runtime_error("Trailing non-whitespace characters after JSON root");
    }
    return v;
  }

 private:
  const std::string& s_;
  size_t pos_;

  void skip_ws() {
    while (pos_ < s_.size()) {
      const char c = s_[pos_];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  char peek() const {
    if (pos_ >= s_.size()) throw std::runtime_error("Unexpected end of JSON input");
    return s_[pos_];
  }

  char get() {
    if (pos_ >= s_.size()) throw std::runtime_error("Unexpected end of JSON input");
    return s_[pos_++];
  }

  static void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
      out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
      out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
      out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
  }

  uint32_t parse_hex4() {
    if (pos_ + 4 > s_.size()) throw std::runtime_error("Truncated \\u escape in JSON string");
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = s_[pos_++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(10 + c - 'a');
      else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(10 + c - 'A');
      else throw std::runtime_error("Invalid hex in \\u escape in JSON string");
    }
    return v;
  }

  std::string parse_string() {
    if (get() != '"') throw std::runtime_error("Expected '\"' starting JSON string");
    std::string out;
    while (true) {
      const char c = get();
      if (c == '"') return out;
      if (static_cast<unsigned char>(c) < 0x20u) {
        throw std::runtime_error("Unescaped control character in JSON string");
      }
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      const char esc = get();
      switch (esc) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          uint32_t cp = parse_hex4();
          if (cp >= 0xD800u && cp <= 0xDBFFu && pos_ + 2 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
            pos_ += 2;
            const uint32_t low = parse_hex4();
            if (low >= 0xDC00u && low <= 0xDFFFu) {
              cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
            }
          }
          append_utf8(out, cp);
          break;
        }
        default:
          throw std::runtime_error("Unsupported escape in JSON string");
      }
    }
  }

  JsonValue parse_val(int depth) {
    if (depth > 64) throw std::runtime_error("JSON nesting depth exceeded 64");
    skip_ws();
    const char c = peek();
    if (c == '"') {
      JsonValue v;
      v.kind = JsonValue::Kind::String;
      v.str_val = parse_string();
      return v;
    }
    if (c == '{') {
      get();
      JsonValue v;
      v.kind = JsonValue::Kind::Object;
      skip_ws();
      if (peek() == '}') {
        get();
        return v;
      }
      while (true) {
        skip_ws();
        std::string key = parse_string();
        skip_ws();
        if (get() != ':') throw std::runtime_error("Expected ':' in JSON object");
        JsonValue val = parse_val(depth + 1);
        v.obj_val.emplace_back(std::move(key), std::move(val));
        skip_ws();
        const char sep = get();
        if (sep == '}') break;
        if (sep != ',') throw std::runtime_error("Expected ',' or '}' in JSON object");
      }
      return v;
    }
    if (c == '[') {
      get();
      JsonValue v;
      v.kind = JsonValue::Kind::Array;
      skip_ws();
      if (peek() == ']') {
        get();
        return v;
      }
      while (true) {
        v.arr_val.push_back(parse_val(depth + 1));
        skip_ws();
        const char sep = get();
        if (sep == ']') break;
        if (sep != ',') throw std::runtime_error("Expected ',' or ']' in JSON array");
      }
      return v;
    }
    if (c == 't') {
      if (s_.compare(pos_, 4, "true") != 0) throw std::runtime_error("Invalid JSON literal starting with 't'");
      pos_ += 4;
      JsonValue v;
      v.kind = JsonValue::Kind::Bool;
      v.bool_val = true;
      return v;
    }
    if (c == 'f') {
      if (s_.compare(pos_, 5, "false") != 0) throw std::runtime_error("Invalid JSON literal starting with 'f'");
      pos_ += 5;
      JsonValue v;
      v.kind = JsonValue::Kind::Bool;
      v.bool_val = false;
      return v;
    }
    if (c == 'n') {
      if (s_.compare(pos_, 4, "null") != 0) throw std::runtime_error("Invalid JSON literal starting with 'n'");
      pos_ += 4;
      JsonValue v;
      v.kind = JsonValue::Kind::Null;
      return v;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
      const size_t start = pos_;
      if (s_[pos_] == '-') ++pos_;
      if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        throw std::runtime_error("Invalid JSON number");
      }
      if (s_[pos_] == '0') {
        ++pos_;
      } else {
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
      }
      if (pos_ < s_.size() && s_[pos_] == '.') {
        ++pos_;
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
          throw std::runtime_error("Invalid fraction in JSON number");
        }
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
      }
      if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
        ++pos_;
        if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
          throw std::runtime_error("Invalid exponent in JSON number");
        }
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
      }
      JsonValue v;
      v.kind = JsonValue::Kind::Number;
      v.str_val = s_.substr(start, pos_ - start);
      return v;
    }
    throw std::runtime_error(std::string("Unexpected character in JSON: ") + c);
  }
};

inline JsonValue parse_json_file_strict(const fs::path& p, FileDigest* out_digest = nullptr) {
  assert_no_journal_path(p, "parse_json_file_strict");
  std::ifstream in(p, std::ios::binary);
  if (!in) throw std::runtime_error("Unable to open JSON file: " + p.string());
  std::ostringstream buf;
  buf << in.rdbuf();
  if (in.bad()) throw std::runtime_error("Failed reading JSON file: " + p.string());
  const std::string content = buf.str();
  if (out_digest != nullptr) {
    Sha256Hasher h;
    h.update(reinterpret_cast<const uint8_t*>(content.data()), content.size());
    *out_digest = FileDigest{p.string(), static_cast<uint64_t>(content.size()), h.finalize_hex()};
  }
  MiniJsonParser parser(content);
  return parser.parse_root();
}

struct BoundSourceEntry {
  std::string label;
  FileDigest digest;
  bool modified_from_h46 = false;
  std::string h46_sha256;
};

struct BoundBuildProvenance {
  bool bound = false;
  FileDigest build_manifest;
  std::string expected_build_manifest_sha256;
  std::string preflight_dir;
  std::string preflight_manifest_sha256;
  std::string protocol_sha256;
  std::string prepared_dir;
  std::string prepared_manifest_sha256;
  std::string h46_reference_binary_sha256;
  bool shared_correction_applied = false;
  std::string shared_correction_id;
  bool original_a_equivalent = false;
  bool original_h46_device_equivalent = false;
  std::string protocol_amendment_id;
  std::string protocol_amendment_sha256;
  FileDigest compile_ledger;
  FileDigest depfile_before_report;
  FileDigest depfile_after_report;
  FileDigest depfile_comparison_report;
  uint64_t dependency_count = 0;
  bool dependency_drift_free = false;
  uint64_t unmodified_h46_sources_verified_count = 0;
  std::vector<BoundSourceEntry> generated_and_modified_sources;
  std::vector<BoundSourceEntry> added_sources;
  std::vector<BoundSourceEntry> diff_files;
};

inline FileDigest verify_digest_record_on_disk(const JsonValue& rec, const char* label) {
  const std::string& path_str = rec.req("path", label).as_str(label);
  const uint64_t expected_sz = rec.req("size_bytes", label).as_u64(label);
  const std::string& expected_sha = rec.req("sha256", label).as_str(label);
  const fs::path p(path_str);
  assert_no_journal_path(p, label);
  if (!fs::is_regular_file(p)) {
    throw std::runtime_error(std::string("Missing bound provenance file for ") + label + ": " + path_str);
  }
  const FileDigest actual = hash_file(p);
  if (actual.size_bytes != expected_sz || actual.sha256 != expected_sha) {
    throw std::runtime_error(
        std::string("Provenance hash/size mismatch for ") + label + " (" + path_str + "): expected sha256=" +
        expected_sha + ", got sha256=" + actual.sha256);
  }
  return actual;
}

inline std::string variant_key_from_arm(const char* binary_arm) {
  if (std::strcmp(binary_arm, "A") == 0) return "a";
  if (std::strcmp(binary_arm, "B") == 0) return "b";
  if (std::strcmp(binary_arm, "Trace") == 0) return "trace";
  if (std::strcmp(binary_arm, "Step5Diag") == 0) return "diag";
  throw std::runtime_error(std::string("Unsupported binary_arm for provenance lookup: ") + binary_arm);
}

inline BoundBuildProvenance verify_completed_build_provenance(
    const fs::path& requested_manifest,
    const std::string& expected_manifest_sha256,
    const std::string& expected_protocol_sha256,
    const char* binary_arm,
    const FileDigest& running_exe,
    const char* expected_stage = "search",
    const char* default_manifest_name = "search_build_manifest.json") {
  const fs::path bm_path = !requested_manifest.empty()
      ? requested_manifest
      : (fs::path(running_exe.path).parent_path().parent_path() / default_manifest_name);
  assert_no_journal_path(bm_path, "--build-manifest");
  if (!fs::is_regular_file(bm_path)) {
    if (requested_manifest.empty()) {
      return BoundBuildProvenance{};
    }
    throw std::runtime_error("Missing completed build manifest for request provenance: " + bm_path.string());
  }

  BoundBuildProvenance prov{};
  const JsonValue bm = parse_json_file_strict(bm_path, &prov.build_manifest);
  prov.expected_build_manifest_sha256 = expected_manifest_sha256;
  if (!expected_manifest_sha256.empty() && prov.build_manifest.sha256 != expected_manifest_sha256) {
    throw std::runtime_error(
        "Completed search_build_manifest.json SHA-256 mismatch against --expected-build-manifest-sha256: expected " +
        expected_manifest_sha256 + ", got " + prov.build_manifest.sha256);
  }
  if (bm.req("status", "search_build_manifest").as_str("status") != "BUILT") {
    throw std::runtime_error("search_build_manifest.json status is not BUILT");
  }
  if (bm.req("stage", "search_build_manifest").as_str("stage") != expected_stage) {
    throw std::runtime_error(std::string("search_build_manifest.json stage is not ") + expected_stage);
  }

  const JsonValue* standalone_ptr = bm.find("standalone");
  if (standalone_ptr != nullptr && standalone_ptr->kind == JsonValue::Kind::Bool && standalone_ptr->bool_val) {
    return BoundBuildProvenance{};
  }

  const JsonValue& fp = bm.req("frozen_preflight", "search_build_manifest");
  prov.preflight_dir = fp.req("preflight_dir", "frozen_preflight").as_str("preflight_dir");
  prov.preflight_manifest_sha256 = fp.req("preflight_manifest_sha256", "frozen_preflight").as_str("preflight_manifest_sha256");
  prov.protocol_sha256 = fp.req("protocol_sha256", "frozen_preflight").as_str("protocol_sha256");
  if (prov.protocol_sha256 != expected_protocol_sha256) {
    throw std::runtime_error(
        "--protocol-sha256 (" + expected_protocol_sha256 + ") disagrees with search_build_manifest protocol_sha256 (" +
        prov.protocol_sha256 + ")");
  }

  const JsonValue& prep = bm.req("frozen_prepared", "search_build_manifest");
  prov.prepared_dir = prep.req("prepared_dir", "frozen_prepared").as_str("prepared_dir");
  prov.prepared_manifest_sha256 = prep.req("prepared_manifest_sha256", "frozen_prepared").as_str("prepared_manifest_sha256");

  prov.h46_reference_binary_sha256 =
      bm.req("frozen_h46_reference", "search_build_manifest")
          .req("binary", "frozen_h46_reference")
          .req("sha256", "frozen_h46_reference.binary")
          .as_str("h46 binary sha256");

  const std::string v_key = variant_key_from_arm(binary_arm);
  const JsonValue& v_rec = bm.req("variants", "search_build_manifest").req(v_key, "variants");
  const JsonValue& bin_rec = v_rec.req("binary", "variant.binary");
  const std::string& rec_bin_sha = bin_rec.req("sha256", "variant.binary.sha256").as_str("binary.sha256");
  const uint64_t rec_bin_sz = bin_rec.req("size_bytes", "variant.binary.size_bytes").as_u64("binary.size_bytes");
  if (rec_bin_sha != running_exe.sha256 || rec_bin_sz != running_exe.size_bytes) {
    throw std::runtime_error(
        "Running executable SHA-256/size does not match bound variant '" + v_key + "' binary in " + bm_path.string());
  }

  std::vector<std::pair<std::string, FileDigest>> verified_staged_by_path;
  const JsonValue& staging = v_rec.req("staging", "variant.staging");
  const JsonValue& copied_files = staging.req("copied_files", "variant.staging.copied_files");
  for (const auto& kv : copied_files.as_obj("copied_files")) {
    const FileDigest dig = verify_digest_record_on_disk(kv.second, ("copied_files." + kv.first).c_str());
    verified_staged_by_path.emplace_back(normalize_output_dir_path(fs::path(dig.path)).string(), dig);
    const bool mod = kv.second.req("modified_from_h46", "modified_from_h46").as_bool("modified_from_h46");
    if (mod) {
      BoundSourceEntry entry;
      entry.label = kv.first;
      entry.digest = dig;
      entry.modified_from_h46 = true;
      entry.h46_sha256 = kv.second.req("h46_sha256", "h46_sha256").as_str("h46_sha256");
      prov.generated_and_modified_sources.push_back(std::move(entry));
    } else {
      ++prov.unmodified_h46_sources_verified_count;
    }
  }

  const JsonValue& added_files = staging.req("added_files", "variant.staging.added_files");
  for (const auto& kv : added_files.as_obj("added_files")) {
    const FileDigest dig = verify_digest_record_on_disk(kv.second, ("added_files." + kv.first).c_str());
    verified_staged_by_path.emplace_back(normalize_output_dir_path(fs::path(dig.path)).string(), dig);
    BoundSourceEntry entry;
    entry.label = kv.first;
    entry.digest = dig;
    prov.added_sources.push_back(std::move(entry));
  }

  const JsonValue& diff_files = staging.req("diff_files", "variant.staging.diff_files");
  for (const auto& kv : diff_files.as_obj("diff_files")) {
    const FileDigest dig = verify_digest_record_on_disk(kv.second, ("diff_files." + kv.first).c_str());
    BoundSourceEntry entry;
    entry.label = kv.first;
    entry.digest = dig;
    prov.diff_files.push_back(std::move(entry));
  }

  const JsonValue& dep_info = bm.req("depfile_analysis", "search_build_manifest").req(v_key, "depfile_analysis");
  prov.compile_ledger = verify_digest_record_on_disk(dep_info.req("compile_ledger_file", "compile_ledger_file"), "compile_ledger_file");
  const FileDigest comp_ledger_check = hash_file(fs::path(prov.compile_ledger.path));
  (void)comp_ledger_check;

  const JsonValue& dep_before_rec = dep_info.req("depfile_before_hashes", "depfile_before_hashes");
  const JsonValue& dep_after_rec = dep_info.req("depfile_after_hashes", "depfile_after_hashes");
  const JsonValue& dep_cmp_rec = dep_info.req("before_after_comparison_file", "before_after_comparison_file");

  const FileDigest expected_before = verify_digest_record_on_disk(dep_before_rec, "depfile_before_hashes");
  const FileDigest expected_after = verify_digest_record_on_disk(dep_after_rec, "depfile_after_hashes");
  const FileDigest expected_cmp = verify_digest_record_on_disk(dep_cmp_rec, "before_after_comparison_file");

  const JsonValue before_doc = parse_json_file_strict(fs::path(expected_before.path), &prov.depfile_before_report);
  const JsonValue after_doc = parse_json_file_strict(fs::path(expected_after.path), &prov.depfile_after_report);
  const JsonValue cmp_doc = parse_json_file_strict(fs::path(expected_cmp.path), &prov.depfile_comparison_report);
  if (prov.depfile_before_report.sha256 != expected_before.sha256 ||
      prov.depfile_after_report.sha256 != expected_after.sha256 ||
      prov.depfile_comparison_report.sha256 != expected_cmp.sha256) {
    throw std::runtime_error("Dependency report modified concurrently during provenance verification");
  }

  prov.dependency_drift_free = cmp_doc.req("drift_free", "depfile_comparison").as_bool("drift_free");
  if (!prov.dependency_drift_free) {
    throw std::runtime_error("Bound build dependency comparison reports drift_free=false");
  }
  const uint64_t before_cnt = before_doc.req("dependency_count", "depfile_before").as_u64("before.dependency_count");
  const uint64_t after_cnt = after_doc.req("dependency_count", "depfile_after").as_u64("after.dependency_count");
  const auto& after_deps = after_doc.req("dependencies", "depfile_after").as_arr("dependencies");
  if (after_cnt == 0 || before_cnt != after_cnt || after_deps.size() != after_cnt) {
    throw std::runtime_error("Inconsistent or empty dependency_count in bound after-compile depfile report");
  }
  for (const auto& d_item : after_deps) {
    const std::string& d_path = d_item.req("path", "dep").as_str("dep.path");
    const std::string& d_sha = d_item.req("sha256", "dep").as_str("dep.sha256");
    const std::string& d_cat = d_item.req("category", "dep").as_str("dep.category");
    if (d_sha.size() != 64u) {
      throw std::runtime_error("Malformed sha256 inside bound dependency report for " + d_path);
    }
    if (d_cat == "variant_h46_copy" || d_cat == "search_added") {
      const std::string norm_dp = normalize_output_dir_path(fs::path(d_path)).string();
      bool matched = false;
      for (const auto& pair_item : verified_staged_by_path) {
        if (pair_item.first == norm_dp) {
          if (pair_item.second.sha256 != d_sha) {
            throw std::runtime_error("Depfile report sha256 disagrees with verified staged file: " + d_path);
          }
          matched = true;
          break;
        }
      }
      if (!matched) {
        throw std::runtime_error("Depfile report references unverified variant dependency: " + d_path);
      }
    }
  }
  prov.dependency_count = after_cnt;

  const JsonValue* sc_ptr = bm.find("shared_correction");
  if (sc_ptr != nullptr && sc_ptr->kind != JsonValue::Kind::Null) {
    const JsonValue& sc = *sc_ptr;
    prov.shared_correction_applied = sc.req("applied", "shared_correction.applied").as_bool("applied");
    if (prov.shared_correction_applied) {
      prov.shared_correction_id =
          sc.req("shared_correction_id", "shared_correction.shared_correction_id").as_str("shared_correction_id");
      prov.original_a_equivalent =
          sc.req("original_a_equivalent", "shared_correction.original_a_equivalent").as_bool("original_a_equivalent");
      prov.original_h46_device_equivalent =
          sc.req("original_h46_device_equivalent", "shared_correction.original_h46_device_equivalent")
              .as_bool("original_h46_device_equivalent");
      if (prov.original_a_equivalent || prov.original_h46_device_equivalent) {
        throw std::runtime_error(
            "Build manifest cannot claim original_a_equivalent or original_h46_device_equivalent when shared_correction is applied");
      }
      const JsonValue& pa = bm.req("protocol_amendment", "build_manifest.protocol_amendment");
      prov.protocol_amendment_id =
          pa.req("amendment_id", "protocol_amendment.amendment_id").as_str("amendment_id");
      const JsonValue& pa_file = pa.req("file", "protocol_amendment.file");
      const FileDigest pa_dig = verify_digest_record_on_disk(pa_file, "protocol_amendment.file");
      prov.protocol_amendment_sha256 = pa_dig.sha256;
      const std::string& pa_sc_id =
          pa.req("shared_correction_id", "protocol_amendment.shared_correction_id").as_str("shared_correction_id");
      if (pa_sc_id != prov.shared_correction_id) {
        throw std::runtime_error("Build manifest protocol_amendment shared_correction_id mismatch");
      }
      const std::string& pa_parent_proto =
          pa.req("parent_protocol", "protocol_amendment.parent_protocol")
              .req("protocol_sha256", "parent_protocol.protocol_sha256")
              .as_str("parent_protocol.protocol_sha256");
      if (pa_parent_proto != prov.protocol_sha256) {
        throw std::runtime_error("Build manifest protocol_amendment parent_protocol.protocol_sha256 mismatch");
      }
    } else {
      prov.original_a_equivalent = (v_key == "a");
      prov.original_h46_device_equivalent = (v_key == "a");
    }
  } else {
    prov.shared_correction_applied = false;
    prov.original_a_equivalent = (v_key == "a");
    prov.original_h46_device_equivalent = (v_key == "a");
  }

  prov.bound = true;
  return prov;
}

inline void write_executable_digest_json(std::ostringstream& js, const FileDigest& d) {
  js << "{\n"
     << "    \"path\": \"" << json_escape(d.path) << "\",\n"
     << "    \"size_bytes\": " << d.size_bytes << ",\n"
     << "    \"sha256\": \"" << json_escape(d.sha256) << "\"\n"
     << "  }";
}

inline void write_digest_field_json(std::ostringstream& js, const FileDigest& d, const char* indent) {
  js << "{\n"
     << indent << "  \"path\": \"" << json_escape(d.path) << "\",\n"
     << indent << "  \"size_bytes\": " << d.size_bytes << ",\n"
     << indent << "  \"sha256\": \"" << json_escape(d.sha256) << "\"\n"
     << indent << "}";
}

inline void write_bound_source_array_json(
    std::ostringstream& js,
    const std::vector<BoundSourceEntry>& items,
    bool include_h46_sha) {
  js << "[\n";
  for (size_t i = 0; i < items.size(); ++i) {
    const auto& it = items[i];
    js << "      {\n"
       << "        \"label\": \"" << json_escape(it.label) << "\",\n"
       << "        \"path\": \"" << json_escape(it.digest.path) << "\",\n"
       << "        \"size_bytes\": " << it.digest.size_bytes << ",\n"
       << "        \"sha256\": \"" << json_escape(it.digest.sha256) << "\"";
    if (include_h46_sha) {
      js << ",\n        \"modified_from_h46\": " << (it.modified_from_h46 ? "true" : "false")
         << ",\n        \"h46_sha256\": \"" << json_escape(it.h46_sha256) << "\"";
    }
    js << "\n      }" << (i + 1 < items.size() ? "," : "") << "\n";
  }
  js << "    ]";
}

inline void write_build_provenance_json(std::ostringstream& js, const BoundBuildProvenance& prov) {
  if (!prov.bound) {
    js << "{\n"
       << "    \"completed_build_manifest_bound\": false,\n"
       << "    \"status\": \"PENDING_COMPLETED_BUILD_MANIFEST\",\n"
       << "    \"note\": \"Runtime inspection precedes final search_build_manifest.json creation; no completed build identity claimed here.\"\n"
       << "  }";
    return;
  }
  js << "{\n"
     << "    \"completed_build_manifest_bound\": true,\n"
     << "    \"status\": \"BOUND_AND_VERIFIED_ON_DISK\",\n"
     << "    \"build_manifest\": ";
  write_digest_field_json(js, prov.build_manifest, "    ");
  js << ",\n"
     << "    \"expected_build_manifest_sha256\": "
     << (prov.expected_build_manifest_sha256.empty() ? "null" : ("\"" + json_escape(prov.expected_build_manifest_sha256) + "\""))
     << ",\n"
     << "    \"preflight_dir\": \"" << json_escape(prov.preflight_dir) << "\",\n"
     << "    \"preflight_manifest_sha256\": \"" << json_escape(prov.preflight_manifest_sha256) << "\",\n"
     << "    \"protocol_sha256\": \"" << json_escape(prov.protocol_sha256) << "\",\n"
     << "    \"prepared_dir\": \"" << json_escape(prov.prepared_dir) << "\",\n"
     << "    \"prepared_manifest_sha256\": \"" << json_escape(prov.prepared_manifest_sha256) << "\",\n"
     << "    \"h46_reference_binary_sha256\": \"" << json_escape(prov.h46_reference_binary_sha256) << "\",\n"
     << "    \"shared_correction_applied\": " << (prov.shared_correction_applied ? "true" : "false") << ",\n"
     << "    \"shared_correction_id\": "
     << (prov.shared_correction_id.empty() ? "null" : ("\"" + json_escape(prov.shared_correction_id) + "\"")) << ",\n"
     << "    \"original_a_equivalent\": " << (prov.original_a_equivalent ? "true" : "false") << ",\n"
     << "    \"original_h46_device_equivalent\": " << (prov.original_h46_device_equivalent ? "true" : "false") << ",\n"
     << "    \"protocol_amendment_id\": "
     << (prov.protocol_amendment_id.empty() ? "null" : ("\"" + json_escape(prov.protocol_amendment_id) + "\"")) << ",\n"
     << "    \"protocol_amendment_sha256\": "
     << (prov.protocol_amendment_sha256.empty() ? "null" : ("\"" + json_escape(prov.protocol_amendment_sha256) + "\"")) << ",\n"
     << "    \"compile_ledger\": ";
  write_digest_field_json(js, prov.compile_ledger, "    ");
  js << ",\n"
     << "    \"dependency_reports\": {\n"
     << "      \"dependency_count\": " << prov.dependency_count << ",\n"
     << "      \"drift_free\": " << (prov.dependency_drift_free ? "true" : "false") << ",\n"
     << "      \"before\": ";
  write_digest_field_json(js, prov.depfile_before_report, "      ");
  js << ",\n"
     << "      \"after\": ";
  write_digest_field_json(js, prov.depfile_after_report, "      ");
  js << ",\n"
     << "      \"before_after_comparison\": ";
  write_digest_field_json(js, prov.depfile_comparison_report, "      ");
  js << "\n    },\n"
     << "    \"unmodified_h46_sources_verified_count\": " << prov.unmodified_h46_sources_verified_count << ",\n"
     << "    \"generated_and_modified_sources\": ";
  write_bound_source_array_json(js, prov.generated_and_modified_sources, true);
  js << ",\n"
     << "    \"added_sources\": ";
  write_bound_source_array_json(js, prov.added_sources, false);
  js << ",\n"
     << "    \"diff_files\": ";
  write_bound_source_array_json(js, prov.diff_files, false);
  js << "\n  }";
}

struct LoadedLibraryInfo {
  std::string dlpi_name;
  std::string resolved_path;
  std::string base_addr_hex;
  bool on_disk = false;
  uint64_t size_bytes = 0;
  std::string sha256;
};

inline int dl_collect_cb(struct dl_phdr_info* info, size_t /*size*/, void* data) {
  auto* out = static_cast<std::vector<LoadedLibraryInfo>*>(data);
  LoadedLibraryInfo rec;
  rec.dlpi_name = (info->dlpi_name != nullptr) ? std::string(info->dlpi_name) : std::string("");
  std::ostringstream addr;
  addr << "0x" << std::hex << static_cast<unsigned long long>(info->dlpi_addr);
  rec.base_addr_hex = addr.str();
  if (rec.dlpi_name.empty()) {
    char exe_buf[4096];
    ssize_t n = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (n > 0) {
      exe_buf[n] = '\0';
      rec.resolved_path = std::string(exe_buf);
    } else {
      rec.resolved_path = "<self_exe>";
    }
  } else {
    rec.resolved_path = rec.dlpi_name;
  }
  if (!contains_journal_ci(rec.resolved_path) && !rec.resolved_path.empty() &&
      rec.resolved_path.front() == '/' && fs::is_regular_file(rec.resolved_path)) {
    try {
      FileDigest dig = hash_file(rec.resolved_path);
      rec.on_disk = true;
      rec.size_bytes = dig.size_bytes;
      rec.sha256 = dig.sha256;
    } catch (...) {
      rec.on_disk = false;
    }
  }
  out->push_back(std::move(rec));
  return 0;
}

inline std::vector<LoadedLibraryInfo> capture_loaded_libraries() {
  std::vector<LoadedLibraryInfo> libs;
  dl_iterate_phdr(dl_collect_cb, &libs);
  return libs;
}

struct GpuDeviceInfo {
  int ordinal = -1;
  std::string name;
  std::string uuid;
  int sm_count = 0;
  int regs_per_block = 0;
  size_t shared_mem_per_multiprocessor = 0;
};

inline GpuDeviceInfo select_expected_gpu3() {
  int count = 0;
  cudaError_t err = cudaGetDeviceCount(&count);
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("cudaGetDeviceCount failed: ") + cudaGetErrorString(err));
  }
  if (count <= 0) throw std::runtime_error("No CUDA devices visible");
  int target_dev = -1;
  cudaDeviceProp target_prop{};
  for (int dev = 0; dev < count; ++dev) {
    cudaDeviceProp prop{};
    err = cudaGetDeviceProperties(&prop, dev);
    if (err != cudaSuccess) {
      throw std::runtime_error(std::string("cudaGetDeviceProperties failed: ") + cudaGetErrorString(err));
    }
    if (std::memcmp(prop.uuid.bytes, kExpectedGpu3Uuid, 16) == 0) {
      target_dev = dev;
      target_prop = prop;
      break;
    }
  }
  if (target_dev < 0) {
    target_dev = 0;
    err = cudaGetDeviceProperties(&target_prop, target_dev);
    if (err != cudaSuccess) {
      throw std::runtime_error(std::string("cudaGetDeviceProperties(0) failed: ") + cudaGetErrorString(err));
    }
  }
  err = cudaSetDevice(target_dev);
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("cudaSetDevice failed: ") + cudaGetErrorString(err));
  }
  // Force CUDA primary context creation so shared libraries (libcuda/nvrtc/etc.) are mapped.
  err = cudaFree(nullptr);
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("cudaFree(nullptr) init failed: ") + cudaGetErrorString(err));
  }
  return GpuDeviceInfo{
      target_dev,
      std::string(target_prop.name),
      format_uuid(reinterpret_cast<const uint8_t*>(target_prop.uuid.bytes)),
      target_prop.multiProcessorCount,
      target_prop.regsPerBlock,
      target_prop.sharedMemPerMultiprocessor,
  };
}

inline uint32_t parse_strict_u32(const std::string& raw, const std::string& flag) {
  if (raw.empty()) throw std::runtime_error("Empty unsigned integer for " + flag);
  for (unsigned char ch : raw) {
    if (!std::isdigit(ch)) {
      throw std::runtime_error("Malformed unsigned integer for " + flag + ": " + raw);
    }
  }
  errno = 0;
  char* endptr = nullptr;
  unsigned long long v = std::strtoull(raw.c_str(), &endptr, 10);
  if (errno == ERANGE || endptr != raw.c_str() + raw.size() || v > std::numeric_limits<uint32_t>::max()) {
    throw std::runtime_error("Out-of-range unsigned integer for " + flag + ": " + raw);
  }
  return static_cast<uint32_t>(v);
}

inline int64_t parse_strict_i64(const std::string& raw, const std::string& flag) {
  if (raw.empty()) throw std::runtime_error("Empty integer for " + flag);
  size_t start = 0;
  if (raw[0] == '-') start = 1;
  if (start >= raw.size()) throw std::runtime_error("Malformed integer for " + flag + ": " + raw);
  for (size_t i = start; i < raw.size(); ++i) {
    if (!std::isdigit(static_cast<unsigned char>(raw[i]))) {
      throw std::runtime_error("Malformed integer for " + flag + ": " + raw);
    }
  }
  errno = 0;
  char* endptr = nullptr;
  long long v = std::strtoll(raw.c_str(), &endptr, 10);
  if (errno == ERANGE || endptr != raw.c_str() + raw.size()) {
    throw std::runtime_error("Out-of-range integer for " + flag + ": " + raw);
  }
  return static_cast<int64_t>(v);
}

inline float parse_strict_float(const std::string& raw, const std::string& flag) {
  if (raw.empty()) throw std::runtime_error("Empty float for " + flag);
  for (unsigned char ch : raw) {
    if (std::isspace(ch)) throw std::runtime_error("Whitespace not allowed in " + flag + ": " + raw);
  }
  errno = 0;
  char* endptr = nullptr;
  float v = std::strtof(raw.c_str(), &endptr);
  if (errno == ERANGE || endptr != raw.c_str() + raw.size() || !std::isfinite(v)) {
    throw std::runtime_error("Malformed or non-finite float for " + flag + ": " + raw);
  }
  return v;
}

inline std::string parse_strict_sha256_hex(const std::string& raw, const std::string& flag) {
  if (raw.size() != 64) {
    throw std::runtime_error(flag + " must be a 64-character SHA-256 hex digest, got length " + std::to_string(raw.size()));
  }
  std::string norm;
  norm.reserve(64);
  for (unsigned char ch : raw) {
    if (!std::isxdigit(ch)) {
      throw std::runtime_error(flag + " contains non-hex characters: " + raw);
    }
    norm.push_back(static_cast<char>(std::tolower(ch)));
  }
  return norm;
}

inline std::array<uint32_t, 4> parse_strict_bridge_caps(
    const std::string& raw, const std::string& flag = "--bridge-caps") {
  std::vector<std::string> parts;
  std::stringstream ss(raw);
  std::string item;
  while (std::getline(ss, item, ',')) {
    parts.push_back(item);
  }
  if (!raw.empty() && raw.back() == ',') {
    throw std::runtime_error("Trailing comma in " + flag + ": " + raw);
  }
  if (parts.size() != 4) {
    throw std::runtime_error(flag + " requires exactly 4 comma-separated unsigned integers: " + raw);
  }
  std::array<uint32_t, 4> caps{};
  for (size_t i = 0; i < 4; ++i) {
    caps[i] = parse_strict_u32(parts[i], flag);
  }
  return caps;
}

inline uint32_t pack_u8x4(const std::array<uint32_t, 4>& v) {
  return (v[0] & 0xFFu) |
         ((v[1] & 0xFFu) << 8u) |
         ((v[2] & 0xFFu) << 16u) |
         ((v[3] & 0xFFu) << 24u);
}

inline double ordinary_median(std::vector<double> values) {
  if (values.empty()) return std::numeric_limits<double>::quiet_NaN();
  std::sort(values.begin(), values.end());
  const size_t n = values.size();
  if ((n & 1ULL) == 1ULL) {
    return values[n / 2];
  }
  return 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

inline void write_text_checked(const fs::path& path, const std::string& content) {
  assert_no_journal_path(path, "write_text_checked");
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("Unable to open text file for writing: " + path.string());
  out.write(content.data(), static_cast<std::streamsize>(content.size()));
  out.flush();
  if (!out) throw std::runtime_error("Failed writing text file: " + path.string());
  out.close();
  if (!out) throw std::runtime_error("Failed closing text file: " + path.string());
}

template <typename T>
inline void write_raw_checked(const fs::path& path, const T* data, size_t count) {
  assert_no_journal_path(path, "write_raw_checked");
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("Unable to open binary file for writing: " + path.string());
  if (count > 0 && data != nullptr) {
    out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(T)));
  }
  out.flush();
  if (!out) throw std::runtime_error("Failed writing binary file: " + path.string());
  out.close();
  if (!out) throw std::runtime_error("Failed closing binary file: " + path.string());
}

inline void read_fbin_strict(const fs::path& path, std::vector<float>& data, uint32_t& n_rows, uint32_t& dim, uint32_t exact_dim = 128u, bool slice_limit = false, uint32_t max_rows = 0, uint32_t row_offset = 0) {
  assert_no_journal_path(path, "read_fbin_strict");
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("Unable to open fbin file: " + path.string());
  in.seekg(0, std::ios::end);
  const std::streamoff fsize = in.tellg();
  in.seekg(0, std::ios::beg);
  if (fsize < 8) throw std::runtime_error("Truncated fbin header: " + path.string());
  int32_t total_rows = 0, d = 0;
  in.read(reinterpret_cast<char*>(&total_rows), sizeof(int32_t));
  in.read(reinterpret_cast<char*>(&d), sizeof(int32_t));
  if (!in || total_rows <= 0 || static_cast<uint32_t>(d) != exact_dim) {
    throw std::runtime_error("Invalid fbin header/dim in " + path.string());
  }
  const uint64_t expected_total_bytes = 8ULL + static_cast<uint64_t>(total_rows) * exact_dim * sizeof(float);
  if (static_cast<uint64_t>(fsize) != expected_total_bytes) {
    throw std::runtime_error("fbin file size mismatch in " + path.string());
  }
  dim = static_cast<uint32_t>(d);
  if (slice_limit) {
    if (static_cast<uint64_t>(row_offset) + static_cast<uint64_t>(max_rows) > static_cast<uint64_t>(total_rows)) {
      throw std::runtime_error("Requested query slice exceeds rows in " + path.string());
    }
    n_rows = max_rows;
  } else {
    n_rows = static_cast<uint32_t>(total_rows);
  }
  data.resize(static_cast<size_t>(n_rows) * dim);
  if (n_rows > 0) {
    if (row_offset > 0) {
      in.seekg(static_cast<std::streamoff>(8ULL + static_cast<uint64_t>(row_offset) * dim * sizeof(float)), std::ios::beg);
    }
    in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
    if (!in) throw std::runtime_error("Failed reading fbin body: " + path.string());
    for (float v : data) {
      if (!std::isfinite(v)) throw std::runtime_error("Non-finite float detected in " + path.string());
    }
  }
}

inline void read_spmat_strict(const fs::path& path, std::vector<uint64_t>& masks, uint32_t expected_min_rows, uint32_t max_rows, bool require_single_tag, uint32_t max_valid_tag = 49u) {
  assert_no_journal_path(path, "read_spmat_strict");
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("Unable to open spmat file: " + path.string());
  in.seekg(0, std::ios::end);
  const std::streamoff fsize = in.tellg();
  in.seekg(0, std::ios::beg);
  if (fsize < 24) throw std::runtime_error("Truncated spmat header: " + path.string());
  int64_t nrow = 0, ncol = 0, nnz = 0;
  in.read(reinterpret_cast<char*>(&nrow), sizeof(int64_t));
  in.read(reinterpret_cast<char*>(&ncol), sizeof(int64_t));
  in.read(reinterpret_cast<char*>(&nnz), sizeof(int64_t));
  if (!in || nrow <= 0 || ncol <= 0 || ncol > 64 || nnz < 0) {
    throw std::runtime_error("Invalid spmat dimensions in " + path.string());
  }
  const uint64_t expected_bytes = 24ULL + static_cast<uint64_t>(nrow + 1) * sizeof(int64_t) +
                                  static_cast<uint64_t>(nnz) * sizeof(int32_t);
  if (static_cast<uint64_t>(fsize) != expected_bytes) {
    throw std::runtime_error("spmat file size mismatch in " + path.string());
  }
  if (static_cast<uint64_t>(expected_min_rows) > static_cast<uint64_t>(nrow)) {
    throw std::runtime_error("spmat nrow smaller than requested rows in " + path.string());
  }
  std::vector<int64_t> indptr(static_cast<size_t>(nrow) + 1);
  in.read(reinterpret_cast<char*>(indptr.data()), static_cast<std::streamsize>(indptr.size() * sizeof(int64_t)));
  std::vector<int32_t> indices(static_cast<size_t>(nnz));
  if (nnz > 0) {
    in.read(reinterpret_cast<char*>(indices.data()), static_cast<std::streamsize>(indices.size() * sizeof(int32_t)));
  }
  if (!in) throw std::runtime_error("Failed reading spmat body: " + path.string());
  if (indptr[0] != 0 || indptr[static_cast<size_t>(nrow)] != nnz) {
    throw std::runtime_error("Malformed CSR indptr endpoints in " + path.string());
  }
  for (int64_t r = 0; r < nrow; ++r) {
    if (indptr[r] > indptr[r + 1]) {
      throw std::runtime_error("Non-monotonic CSR indptr in " + path.string());
    }
  }
  const uint32_t read_rows = std::min<uint32_t>(static_cast<uint32_t>(nrow), max_rows);
  masks.assign(read_rows, 0ULL);
  for (uint32_t i = 0; i < read_rows; ++i) {
    uint64_t mask = 0ULL;
    for (int64_t j = indptr[i]; j < indptr[i + 1]; ++j) {
      const int32_t lbl = indices[j];
      if (lbl < 0 || lbl >= ncol || static_cast<uint32_t>(lbl) > max_valid_tag) {
        throw std::runtime_error("Out-of-range spmat label in " + path.string());
      }
      mask |= (1ULL << static_cast<uint32_t>(lbl));
    }
    if (require_single_tag && __builtin_popcountll(mask) != 1) {
      throw std::runtime_error("Query row must have exactly 1 tag in " + path.string());
    }
    masks[i] = mask;
  }
}

struct GenericSpmatCSR {
  uint32_t nrow = 0u;
  uint32_t ncol = 0u;
  std::vector<int64_t> indptr;
  std::vector<int32_t> indices;
};

inline void read_spmat_generic_csr(
    const fs::path& path,
    GenericSpmatCSR& out,
    uint32_t expected_min_rows,
    uint32_t max_rows) {
  assert_no_journal_path(path, "read_spmat_generic_csr");
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("Unable to open spmat file: " + path.string());
  in.seekg(0, std::ios::end);
  const std::streamoff fsize = in.tellg();
  in.seekg(0, std::ios::beg);
  if (fsize < 24) throw std::runtime_error("Truncated spmat header: " + path.string());
  int64_t nrow = 0, ncol = 0, nnz = 0;
  in.read(reinterpret_cast<char*>(&nrow), sizeof(int64_t));
  in.read(reinterpret_cast<char*>(&ncol), sizeof(int64_t));
  in.read(reinterpret_cast<char*>(&nnz), sizeof(int64_t));
  if (!in || nrow <= 0 || ncol <= 0 || nnz < 0) {
    throw std::runtime_error("Invalid spmat dimensions in " + path.string());
  }
  const uint64_t expected_bytes = 24ULL + static_cast<uint64_t>(nrow + 1) * sizeof(int64_t) +
                                  static_cast<uint64_t>(nnz) * sizeof(int32_t);
  if (static_cast<uint64_t>(fsize) != expected_bytes) {
    throw std::runtime_error("spmat file size mismatch in " + path.string());
  }
  if (static_cast<uint64_t>(expected_min_rows) > static_cast<uint64_t>(nrow)) {
    throw std::runtime_error("spmat nrow smaller than requested rows in " + path.string());
  }
  std::vector<int64_t> indptr(static_cast<size_t>(nrow) + 1);
  in.read(reinterpret_cast<char*>(indptr.data()), static_cast<std::streamsize>(indptr.size() * sizeof(int64_t)));
  std::vector<int32_t> indices(static_cast<size_t>(nnz));
  if (nnz > 0) {
    in.read(reinterpret_cast<char*>(indices.data()), static_cast<std::streamsize>(indices.size() * sizeof(int32_t)));
  }
  if (!in) throw std::runtime_error("Failed reading spmat body: " + path.string());
  if (indptr[0] != 0 || indptr[static_cast<size_t>(nrow)] != nnz) {
    throw std::runtime_error("Malformed CSR indptr endpoints in " + path.string());
  }
  for (int64_t r = 0; r < nrow; ++r) {
    if (indptr[r] > indptr[r + 1]) {
      throw std::runtime_error("Non-monotonic CSR indptr in " + path.string());
    }
  }
  const uint32_t read_rows = std::min<uint32_t>(static_cast<uint32_t>(nrow), max_rows);
  const int64_t kept_nnz = indptr[read_rows];
  out.nrow = read_rows;
  out.ncol = static_cast<uint32_t>(ncol);
  out.indptr.assign(indptr.begin(), indptr.begin() + static_cast<ptrdiff_t>(read_rows) + 1);
  out.indices.assign(indices.begin(), indices.begin() + static_cast<ptrdiff_t>(kept_nnz));
  for (int64_t j = 0; j < kept_nnz; ++j) {
    if (out.indices[j] < 0 || static_cast<uint64_t>(out.indices[j]) >= static_cast<uint64_t>(ncol)) {
      throw std::runtime_error("Out-of-range spmat label in " + path.string());
    }
  }
}

inline void read_base_num_attrs_strict(
    const fs::path& path,
    uint32_t expected_n_base,
    uint32_t& out_num_cols,
    std::vector<float>& out_soa) {
  assert_no_journal_path(path, "--base-num-attrs");
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("Unable to open --base-num-attrs: " + path.string());
  uint32_t n_base = 0u, n_cols = 0u;
  in.read(reinterpret_cast<char*>(&n_base), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&n_cols), sizeof(uint32_t));
  if (!in || n_base != expected_n_base || n_cols == 0u) {
    throw std::runtime_error("Invalid header in --base-num-attrs: " + path.string());
  }
  const size_t elems = static_cast<size_t>(n_cols) * static_cast<size_t>(n_base);
  out_soa.resize(elems);
  in.read(reinterpret_cast<char*>(out_soa.data()), static_cast<std::streamsize>(elems * sizeof(float)));
  if (!in) throw std::runtime_error("Failed reading --base-num-attrs body: " + path.string());
  for (float v : out_soa) {
    if (!std::isfinite(v)) throw std::runtime_error("Non-finite float in --base-num-attrs");
  }
  out_num_cols = n_cols;
}

struct QueryRangeRecord {
  uint32_t col_idx;
  float lo;
  float hi;
};

inline void read_query_ranges_strict(
    const fs::path& path,
    uint32_t expected_min_queries,
    uint32_t num_num_cols,
    uint32_t& out_clauses_per_query,
    std::vector<QueryRangeRecord>& out_records) {
  assert_no_journal_path(path, "--query-ranges");
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("Unable to open --query-ranges: " + path.string());
  uint32_t n_q = 0u, n_c = 0u;
  in.read(reinterpret_cast<char*>(&n_q), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&n_c), sizeof(uint32_t));
  if (!in || n_q < expected_min_queries || n_c == 0u || n_c > navix_generic::kMaxClauseRanges) {
    throw std::runtime_error("Invalid header in --query-ranges: " + path.string());
  }
  const size_t total = static_cast<size_t>(n_q) * static_cast<size_t>(n_c);
  out_records.resize(total);
  in.read(reinterpret_cast<char*>(out_records.data()), static_cast<std::streamsize>(total * sizeof(QueryRangeRecord)));
  if (!in) throw std::runtime_error("Failed reading --query-ranges body: " + path.string());
  for (const auto& rec : out_records) {
    if (rec.col_idx == 0xFFFFFFFFu) continue;
    if (rec.col_idx >= num_num_cols) {
      throw std::runtime_error("Out-of-range col_idx in --query-ranges");
    }
    if (!std::isfinite(rec.lo) || !std::isfinite(rec.hi) || rec.lo > rec.hi) {
      throw std::runtime_error("Invalid [lo, hi] interval in --query-ranges");
    }
  }
  out_clauses_per_query = n_c;
}

inline void build_generic_base_attrs_and_annotate_graph(
    const GenericSpmatCSR& base_csr,
    uint32_t n_base,
    uint32_t edge_bits,
    bool build_hop2_bloom,
    uint32_t hop2_group_size,
    uint32_t& out_num_attrs,
    uint32_t& out_words_per_attr,
    uint32_t& out_bloom_k12,
    uint32_t& out_bloom_k32,
    std::vector<uint32_t>& h_attr_bitplanes,
    std::vector<uint32_t>& out_attr_freq,
    std::vector<uint32_t>& h_graph,
    std::vector<uint64_t>& h_graph64,
    std::vector<uint64_t>& h_hop2_bloom64,
    std::vector<uint64_t>& h_hop2_group_bloom64) {
  out_num_attrs = base_csr.ncol;
  out_words_per_attr = (n_base + 31u) >> 5u;
  h_attr_bitplanes.assign(static_cast<size_t>(out_num_attrs) * static_cast<size_t>(out_words_per_attr), 0u);
  out_attr_freq.assign(out_num_attrs, 0u);

  const double avg_attrs = (n_base > 0u)
      ? (static_cast<double>(base_csr.indices.size()) / static_cast<double>(n_base))
      : 0.0;
  out_bloom_k12 = (avg_attrs <= 4.0) ? 2u : 1u;
  out_bloom_k32 = (avg_attrs <= 6.0) ? 3u : 2u;

  const bool use_edge64 = (edge_bits == 64u);
  const bool pack_bloom12 = (!use_edge64) && (n_base <= 0x100000u);
  std::vector<uint32_t> node_bloom_shifted;
  std::vector<uint32_t> node_bloom32;
  std::vector<uint64_t> node_hop1_bit64;
  if (pack_bloom12) node_bloom_shifted.assign(n_base, 0u);
  if (use_edge64) node_bloom32.assign(n_base, 0u);
  if (build_hop2_bloom || hop2_group_size != 0u) node_hop1_bit64.assign(n_base, 0ull);

  for (uint32_t id = 0u; id < n_base; ++id) {
    uint32_t b12 = 0u;
    uint32_t b32 = 0u;
    uint64_t h1_64 = 0ull;
    const uint32_t w_off = id >> 5u;
    const uint32_t bit_mask = 1u << (id & 31u);
    for (int64_t j = base_csr.indptr[id]; j < base_csr.indptr[id + 1]; ++j) {
      const uint32_t attr = static_cast<uint32_t>(base_csr.indices[j]);
      h_attr_bitplanes[static_cast<size_t>(attr) * out_words_per_attr + w_off] |= bit_mask;
      out_attr_freq[attr] += 1u;
      if (pack_bloom12) b12 |= navix_generic::generic_attr_bloom12(attr, out_bloom_k12);
      if (use_edge64) b32 |= navix_generic::generic_attr_bloom32(attr, out_bloom_k32);
      if (build_hop2_bloom || hop2_group_size != 0u) {
        h1_64 |= navix_generic::generic_attr_hop2_bit64(attr, out_num_attrs);
      }
    }
    if (pack_bloom12) node_bloom_shifted[id] = (b12 & 0xFFFu) << 20u;
    if (use_edge64) node_bloom32[id] = b32;
    if (build_hop2_bloom || hop2_group_size != 0u) node_hop1_bit64[id] = h1_64;
  }

  // Build 64-bit per-node 2-hop summary BEFORE annotating h_graph in place.
  if (build_hop2_bloom || hop2_group_size != 0u) {
    h_hop2_bloom64.assign(n_base, 0ull);
    const size_t deg = (n_base > 0u) ? (h_graph.size() / static_cast<size_t>(n_base)) : 0u;
    for (uint32_t b = 0u; b < n_base; ++b) {
      uint64_t h2 = 0ull;
      const size_t row_off = static_cast<size_t>(b) * deg;
      for (size_t e = 0u; e < deg; ++e) {
        const uint32_t nb = h_graph[row_off + e];
        if (nb < n_base) {
          h2 |= node_hop1_bit64[nb];
        }
      }
      h_hop2_bloom64[b] = h2;
    }
  }

  if (hop2_group_size != 0u) {
    const size_t deg = (n_base > 0u) ? (h_graph.size() / static_cast<size_t>(n_base)) : 0u;
    if (deg != 32u || (deg % hop2_group_size) != 0u) {
      throw std::runtime_error("Bridge group summaries require degree 32 and a group size that divides 32");
    }
    const size_t groups_per_row = deg / hop2_group_size;
    h_hop2_group_bloom64.assign(static_cast<size_t>(n_base) * groups_per_row, 0ull);
    for (uint32_t b = 0u; b < n_base; ++b) {
      const size_t row_off = static_cast<size_t>(b) * deg;
      const size_t summary_off = static_cast<size_t>(b) * groups_per_row;
      for (size_t e = 0u; e < deg; ++e) {
        const uint32_t nb = h_graph[row_off + e];
        if (nb < n_base) {
          h_hop2_group_bloom64[summary_off + e / hop2_group_size] |= node_hop1_bit64[nb];
        }
      }
      uint64_t grouped_row_summary = 0ull;
      for (size_t group = 0u; group < groups_per_row; ++group) {
        grouped_row_summary |= h_hop2_group_bloom64[summary_off + group];
      }
      if (grouped_row_summary != h_hop2_bloom64[b]) {
        throw std::runtime_error("Bridge group summaries do not reproduce the full-row summary");
      }
    }
  }

  if (use_edge64) {
    h_graph64.resize(h_graph.size());
    for (size_t e = 0; e < h_graph.size(); ++e) {
      const uint32_t raw_id = h_graph[e];
      if (raw_id < n_base) {
        h_graph64[e] = static_cast<uint64_t>(raw_id) |
                       (static_cast<uint64_t>(node_bloom32[raw_id]) << 32u);
      } else {
        h_graph64[e] = 0xFFFFFFFFULL;
      }
    }
  } else if (pack_bloom12) {
    for (size_t e = 0; e < h_graph.size(); ++e) {
      const uint32_t raw_id = h_graph[e];
      if (raw_id < n_base) {
        h_graph[e] = raw_id | node_bloom_shifted[raw_id];
      }
    }
  }
}

inline void finalize_dnf_clause(
    navix_generic::DnfClause& cl,
    uint32_t n_base,
    uint32_t num_attrs,
    uint32_t bloom_k12,
    uint32_t bloom_k32,
    const std::vector<uint32_t>& attr_freq,
    bool enable_bloom) {
  if (cl.num_cat_attrs > 1u && enable_bloom) {
    std::stable_sort(cl.cat_attr_ids, cl.cat_attr_ids + cl.num_cat_attrs, [&](uint32_t a, uint32_t b) {
      return attr_freq[a] < attr_freq[b];
    });
  }
  uint32_t b12 = 0u;
  uint32_t b32 = 0u;
  uint64_t h2_64 = 0ull;
  if (enable_bloom && cl.num_cat_attrs > 0u) {
    for (uint32_t c = 0u; c < cl.num_cat_attrs; ++c) {
      b12 |= navix_generic::generic_attr_bloom12(cl.cat_attr_ids[c], bloom_k12);
      b32 |= navix_generic::generic_attr_bloom32(cl.cat_attr_ids[c], bloom_k32);
      h2_64 |= navix_generic::generic_attr_hop2_bit64(cl.cat_attr_ids[c], num_attrs);
    }
  }
  cl.q_bloom12_shifted = (enable_bloom && cl.num_cat_attrs > 0u && n_base <= 0x100000u)
                             ? ((b12 & 0xFFFu) << 20u)
                             : 0u;
  cl.q_bloom32 = (enable_bloom && cl.num_cat_attrs > 0u) ? b32 : 0u;
  cl.q_hop2_bloom64 = (enable_bloom && cl.num_cat_attrs > 0u) ? h2_64 : 0ull;
}

inline void read_query_dnf_strict(
    const fs::path& path,
    uint32_t expected_min_queries,
    uint32_t n_base,
    uint32_t num_attrs,
    uint32_t num_num_cols,
    const std::vector<uint32_t>& attr_freq,
    uint32_t bloom_k12,
    uint32_t bloom_k32,
    std::vector<navix_generic::QueryPredicateDesc>& out_preds) {
  assert_no_journal_path(path, "--query-dnf");
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("Unable to open --query-dnf: " + path.string());
  uint32_t n_q = 0u;
  in.read(reinterpret_cast<char*>(&n_q), sizeof(uint32_t));
  if (!in || n_q < expected_min_queries) {
    throw std::runtime_error("Invalid header in --query-dnf: " + path.string());
  }
  out_preds.assign(expected_min_queries, navix_generic::QueryPredicateDesc{});
  for (uint32_t q = 0u; q < expected_min_queries; ++q) {
    uint32_t num_clauses = 0u;
    in.read(reinterpret_cast<char*>(&num_clauses), sizeof(uint32_t));
    if (!in || num_clauses == 0u || num_clauses > navix_generic::kMaxDnfClauses) {
      throw std::runtime_error("Invalid num_clauses in --query-dnf");
    }
    navix_generic::QueryPredicateDesc pred{};
    pred.num_clauses = num_clauses;
    pred.legacy_or_mode = 0u;
    for (uint32_t k = 0u; k < num_clauses; ++k) {
      navix_generic::DnfClause cl{};
      uint32_t n_cat = 0u, n_rng = 0u;
      in.read(reinterpret_cast<char*>(&n_cat), sizeof(uint32_t));
      if (!in || n_cat > navix_generic::kMaxClauseCats) {
        throw std::runtime_error("Invalid n_cat in --query-dnf");
      }
      cl.num_cat_attrs = n_cat;
      if (n_cat > 0u) {
        in.read(reinterpret_cast<char*>(cl.cat_attr_ids), static_cast<std::streamsize>(n_cat * sizeof(uint32_t)));
        for (uint32_t c = 0u; c < n_cat; ++c) {
          if (cl.cat_attr_ids[c] >= num_attrs) {
            throw std::runtime_error("Out-of-range attr ID in --query-dnf");
          }
        }
      }
      in.read(reinterpret_cast<char*>(&n_rng), sizeof(uint32_t));
      if (!in || n_rng > navix_generic::kMaxClauseRanges) {
        throw std::runtime_error("Invalid n_rng in --query-dnf");
      }
      cl.num_range_clauses = n_rng;
      for (uint32_t r = 0u; r < n_rng; ++r) {
        QueryRangeRecord rec{};
        in.read(reinterpret_cast<char*>(&rec), sizeof(QueryRangeRecord));
        if (!in || rec.col_idx >= num_num_cols || !std::isfinite(rec.lo) || !std::isfinite(rec.hi) || rec.lo > rec.hi) {
          throw std::runtime_error("Invalid range record in --query-dnf");
        }
        cl.range_col_idx[r] = rec.col_idx;
        cl.range_lo[r] = rec.lo;
        cl.range_hi[r] = rec.hi;
      }
      finalize_dnf_clause(cl, n_base, num_attrs, bloom_k12, bloom_k32, attr_freq, true);
      pred.clauses[k] = cl;
    }
    out_preds[q] = pred;
  }
}

inline void build_generic_query_predicates(
    const GenericSpmatCSR& query_csr,
    uint32_t n_queries,
    uint32_t n_base,
    uint32_t num_attrs,
    const std::vector<uint32_t>& attr_freq,
    uint32_t cat_mode,
    uint32_t bloom_k12,
    uint32_t bloom_k32,
    uint32_t range_clauses_per_query,
    const std::vector<QueryRangeRecord>& range_records,
    std::vector<navix_generic::QueryPredicateDesc>& out_preds) {
  out_preds.assign(n_queries, navix_generic::QueryPredicateDesc{});
  std::vector<uint32_t> row_attrs;
  for (uint32_t q = 0u; q < n_queries; ++q) {
    navix_generic::QueryPredicateDesc pred{};
    row_attrs.clear();
    for (int64_t j = query_csr.indptr[q]; j < query_csr.indptr[q + 1]; ++j) {
      const uint32_t attr = static_cast<uint32_t>(query_csr.indices[j]);
      if (attr >= num_attrs) {
        throw std::runtime_error("Query attribute ID exceeds base.spmat ncol");
      }
      row_attrs.push_back(attr);
    }
    std::sort(row_attrs.begin(), row_attrs.end());
    row_attrs.erase(std::unique(row_attrs.begin(), row_attrs.end()), row_attrs.end());

    // Pure OR with <= kMaxDnfClauses tags becomes multi-clause DNF so even OR gets Bloom pre-filtering!
    if (cat_mode == 1u && row_attrs.size() >= 1u && row_attrs.size() <= navix_generic::kMaxDnfClauses) {
      pred.num_clauses = static_cast<uint32_t>(row_attrs.size());
      pred.legacy_or_mode = 0u;
      for (uint32_t k = 0u; k < pred.num_clauses; ++k) {
        navix_generic::DnfClause cl{};
        cl.num_cat_attrs = 1u;
        cl.cat_attr_ids[0] = row_attrs[k];
        if (range_clauses_per_query > 0u && !range_records.empty()) {
          for (uint32_t r = 0u; r < range_clauses_per_query; ++r) {
            const auto& rec = range_records[static_cast<size_t>(q) * range_clauses_per_query + r];
            if (rec.col_idx == 0xFFFFFFFFu) continue;
            const uint32_t slot = cl.num_range_clauses;
            cl.range_col_idx[slot] = rec.col_idx;
            cl.range_lo[slot] = rec.lo;
            cl.range_hi[slot] = rec.hi;
            cl.num_range_clauses += 1u;
          }
        }
        finalize_dnf_clause(cl, n_base, num_attrs, bloom_k12, bloom_k32, attr_freq, true);
        pred.clauses[k] = cl;
      }
    } else {
      if (row_attrs.size() > navix_generic::kMaxClauseCats) {
        throw std::runtime_error(
            "Query exceeds kMaxClauseCats (" + std::to_string(navix_generic::kMaxClauseCats) + ")");
      }
      pred.num_clauses = 1u;
      pred.legacy_or_mode = (cat_mode == 1u) ? 1u : 0u;
      navix_generic::DnfClause cl{};
      cl.num_cat_attrs = static_cast<uint32_t>(row_attrs.size());
      for (uint32_t c = 0u; c < cl.num_cat_attrs; ++c) {
        cl.cat_attr_ids[c] = row_attrs[c];
      }
      if (range_clauses_per_query > 0u && !range_records.empty()) {
        for (uint32_t r = 0u; r < range_clauses_per_query; ++r) {
          const auto& rec = range_records[static_cast<size_t>(q) * range_clauses_per_query + r];
          if (rec.col_idx == 0xFFFFFFFFu) continue;
          const uint32_t slot = cl.num_range_clauses;
          cl.range_col_idx[slot] = rec.col_idx;
          cl.range_lo[slot] = rec.lo;
          cl.range_hi[slot] = rec.hi;
          cl.num_range_clauses += 1u;
        }
      }
      finalize_dnf_clause(cl, n_base, num_attrs, bloom_k12, bloom_k32, attr_freq, cat_mode == 0u);
      pred.clauses[0] = cl;
    }
    out_preds[q] = pred;
  }
}

inline void load_cagra_index_v6_strict(const fs::path& path, std::vector<uint32_t>& graph, uint32_t& n_rows, uint32_t& degree, uint32_t expected_rows, bool allow_variable_rows) {
  assert_no_journal_path(path, "load_cagra_index_v6_strict");
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("Unable to open cagra index: " + path.string());
  char dtype[4];
  in.read(dtype, 4);
  if (!in) throw std::runtime_error("Truncated cagra index dtype header: " + path.string());
  auto read_record = [&](void* dst, size_t nbytes) {
    char magic[8];
    in.read(magic, 8);
    if (!in || std::memcmp(magic, "\x93NUMPY", 6) != 0) {
      throw std::runtime_error("Invalid NumPy record header in cagra index: " + path.string());
    }
    uint16_t header_len = 0;
    in.read(reinterpret_cast<char*>(&header_len), 2);
    if (!in) throw std::runtime_error("Truncated NumPy record header length in " + path.string());
    std::string header(header_len, '\0');
    in.read(header.data(), header_len);
    in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(nbytes));
    if (!in) throw std::runtime_error("Truncated cagra index record payload: " + path.string());
  };
  int32_t ver = 0, metric = 0;
  uint32_t kind = 0, rows = 0, dim = 0, deg = 0;
  read_record(&ver, sizeof(int32_t));
  read_record(&kind, sizeof(uint32_t));
  read_record(&rows, sizeof(uint32_t));
  read_record(&dim, sizeof(uint32_t));
  read_record(&deg, sizeof(uint32_t));
  read_record(&metric, sizeof(int32_t));
  if (deg != 32u || dim != kDim) {
    throw std::runtime_error("Unsupported CAGRA graph degree/dim in " + path.string());
  }
  if (allow_variable_rows) {
    if (rows == 0 || rows > 1000000u || rows != expected_rows) {
      throw std::runtime_error("CAGRA rows mismatch against base count in " + path.string());
    }
  } else {
    if (rows != 1000000u || rows != expected_rows) {
      throw std::runtime_error("Canonical CAGRA index must have 1000000 rows in " + path.string());
    }
  }
  n_rows = rows;
  degree = deg;
  graph.resize(static_cast<size_t>(rows) * deg);
  read_record(graph.data(), graph.size() * sizeof(uint32_t));
  for (uint32_t nb : graph) {
    if (nb >= rows || ((nb >> 20u) != 0u)) {
      throw std::runtime_error("Invalid/packed neighbor ID in raw cagra index: " + path.string());
    }
  }
}

template <typename T>
inline void load_exact_raw_file(const fs::path& path, size_t expected_elems, std::vector<T>& out, const char* label) {
  assert_no_journal_path(path, label);
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error(std::string("Unable to open ") + label + ": " + path.string());
  in.seekg(0, std::ios::end);
  const std::streamoff fsize = in.tellg();
  in.seekg(0, std::ios::beg);
  const uint64_t expected_bytes = static_cast<uint64_t>(expected_elems) * sizeof(T);
  if (fsize < 0 || static_cast<uint64_t>(fsize) != expected_bytes) {
    throw std::runtime_error(std::string("Unexpected byte size for ") + label + ": " + path.string());
  }
  out.resize(expected_elems);
  if (expected_elems > 0) {
    in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(expected_bytes));
    if (!in) throw std::runtime_error(std::string("Failed reading ") + label + ": " + path.string());
  }
}

struct SearchOptions {
  fs::path dataset = "data/sift1M";
  fs::path index = "artifacts/cagra_index.bin";
  fs::path truth = "artifacts/tag_only_prefix_truth.i64";
  fs::path output;
  fs::path centroids;
  fs::path entry_ids;
  fs::path cluster_offsets;
  fs::path base_num_attrs;
  fs::path query_ranges;
  fs::path query_dnf;
  fs::path region_offsets;
  fs::path region_members;
  fs::path region_tile_row_offsets;
  fs::path seed_view_map;
  uint32_t dump_routed_seeds = 0u;
  fs::path twohop_feature_cache;
  std::string twohop_feature_order = "feature";
  fs::path seeds_file;  // trace-only
  fs::path build_manifest;
  std::string expected_build_manifest_sha256;
  std::string run_name = "navix_g0_run";
  std::string seed_mode;
  std::string timing_mode = "complete-batch";
  std::string filter_mode = "generic";  // "generic" (default) or "legacy"
  std::string cat_mode = "and";         // "and" (default) or "or"
  std::string region_layout = "none";  // none, geometry, or feature ordering within regions
  uint32_t local_lookup = 0u;
  uint32_t local_tile_budget = 4u;
  uint32_t local_bridge_threshold = 0u;
  uint32_t local_exact_masks = 0u;
  uint32_t edge_bits = 32u;             // 32 (20b ID + 12b Bloom) or 64 (32b ID + 32b Bloom)
  uint32_t hop2_bloom = 0u;             // 1 => precompute 64-bit per-node 2-hop Bloom summary to skip empty Stage-D bridges
  uint32_t bridge_position_masks = 0u;
  uint32_t bridge_empty_pruning = 0u;
  uint32_t bridge_return_pruning = 0u;
  uint32_t bridge_queue_compaction = 0u;
  uint32_t bridge_visit_trace = 0u;
  uint32_t bridge_mask_budget_mib = 256u;
  uint32_t bridge_mask_attribute_major = 0u;
  uint32_t hop2_group_size = 0u;        // 4, 8, or 16 => summarize bridge adjacency in conservative groups
  std::string arm_id;
  std::string protocol_sha256 = "beaacde2de9bac7783e13c76e5f11ff30276c590a79d4abdce75a06aba59774b";
  int64_t block_id = 0;
  bool has_block_id = true;
  bool inspect_runtime_only = false;
  bool allow_noncanonical_shapes = true;  // allow both 1M SIFT1M and smaller subset datasets

  uint32_t queries = 10000;
  uint32_t query_id_offset = 0;  // trace-only
  uint32_t num_seeds_override = kGuidedSeedStride;  // trace-only
  bool has_num_seeds_override = false;
  uint32_t itopk = 64;
  uint32_t cap = 32;
  uint32_t search_width = 4;
  uint32_t budget = 32;
  float threshold = 0.4f;
  uint32_t warmup = 5;
  uint32_t repetitions = 10;
  uint32_t hash_bitlen = NAVIX_HASH_BITLEN;
  uint32_t batch_size = 10000;
  uint32_t seed_pickup = 64;
  uint32_t parent_rank_cap = 64;
  uint32_t seed_tag_probes = 16;
  uint32_t persistent_workers = 504;
  std::array<uint32_t, 4> bridge_caps = {32, 32, 32, 32};
  std::array<uint32_t, 4> parent_fanout = {32, 32, 32, 32};
  uint32_t ordered_bridge_queue = 0;
  uint32_t deficit_scale = 0;
  uint32_t emit_cap = 76;
  uint32_t emit_early = 76;
  uint32_t emit_late = 60;
  uint32_t budget_early = 32;
  uint32_t budget_late = 32;
  uint32_t iter_split = 6;
  uint32_t rank_split = 10;
  uint32_t hard_wave_clamp = 0;
  uint32_t adaptive_stop_tmin = 0;
  uint32_t adaptive_stop_patience = 3;
  float adaptive_stop_ratio = 1.15f;
  uint32_t online_query_schedule = 0;
  uint32_t strict_unsorted_queries = 0;
  uint32_t dynamic_w_early = 0;
  uint32_t dynamic_w_split = 0;
  uint32_t sig_mode = 0;
  uint32_t effective_sig_flags = 0;
};

struct ArmCompileConfig {
  const char* binary_arm;
  bool compiled_guidance_enabled;
  bool compiled_trace_enabled;
  uint32_t compiled_seed_stride;
  const char* endpoint_label = "";
  const char* shared_correction_id = "";
  bool original_a_equivalent = false;
  const char* protocol_amendment_id = "";
  const char* protocol_amendment_sha256 = "";
};

inline bool arm_has_shared_correction(const ArmCompileConfig& arm) {
  return arm.shared_correction_id != nullptr && arm.shared_correction_id[0] != '\0';
}

inline std::string arm_effective_endpoint_label(const ArmCompileConfig& arm) {
  if (arm.endpoint_label != nullptr && arm.endpoint_label[0] != '\0') {
    return std::string(arm.endpoint_label);
  }
  return std::string(arm.binary_arm);
}

inline bool arm_effective_original_a_equivalent(const ArmCompileConfig& arm) {
  if (arm_has_shared_correction(arm)) return false;
  if (arm.original_a_equivalent) return true;
  return (arm.endpoint_label == nullptr || arm.endpoint_label[0] == '\0') &&
         std::strcmp(arm.binary_arm, "A") == 0;
}

inline void verify_arm_provenance_alignment(const ArmCompileConfig& arm, const BoundBuildProvenance& prov) {
  if (!prov.bound) return;
  const bool arm_corr = arm_has_shared_correction(arm);
  if (arm_corr != prov.shared_correction_applied) {
    throw std::runtime_error(
        std::string("Compiled binary shared_correction state does not match bound build manifest: arm_corrected=") +
        (arm_corr ? "true" : "false") + ", manifest_corrected=" +
        (prov.shared_correction_applied ? "true" : "false"));
  }
  if (arm_corr) {
    if (prov.shared_correction_id != arm.shared_correction_id) {
      throw std::runtime_error(
          "Compiled shared_correction_id (" + std::string(arm.shared_correction_id) +
          ") disagrees with build manifest (" + prov.shared_correction_id + ")");
    }
    const std::string exp_am_id = (arm.protocol_amendment_id != nullptr) ? arm.protocol_amendment_id : "";
    const std::string exp_am_sha = (arm.protocol_amendment_sha256 != nullptr) ? arm.protocol_amendment_sha256 : "";
    if (!exp_am_id.empty() && prov.protocol_amendment_id != exp_am_id) {
      throw std::runtime_error(
          "Build manifest protocol_amendment_id (" + prov.protocol_amendment_id +
          ") disagrees with compiled binary (" + exp_am_id + ")");
    }
    if (!exp_am_sha.empty() && prov.protocol_amendment_sha256 != exp_am_sha) {
      throw std::runtime_error(
          "Build manifest protocol_amendment_sha256 (" + prov.protocol_amendment_sha256 +
          ") disagrees with compiled binary (" + exp_am_sha + ")");
    }
  }
}

inline SearchOptions parse_search_options(int argc, char** argv, const ArmCompileConfig& arm) {
  SearchOptions o;
  std::unordered_set<std::string> seen;
  auto take_val = [&](int& idx, const std::string& flag) -> std::string {
    if (!seen.insert(flag).second) throw std::runtime_error("Duplicate CLI flag: " + flag);
    if (idx + 1 >= argc) throw std::runtime_error("Missing value for CLI flag: " + flag);
    return std::string(argv[++idx]);
  };
  auto take_bool_flag = [&](const std::string& flag) {
    if (!seen.insert(flag).second) throw std::runtime_error("Duplicate CLI flag: " + flag);
  };

  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg == "--dataset") { o.dataset = take_val(i, arg); assert_no_journal_path(o.dataset, "--dataset"); }
    else if (arg == "--index") { o.index = take_val(i, arg); assert_no_journal_path(o.index, "--index"); }
    else if (arg == "--ground-truth") { o.truth = take_val(i, arg); assert_no_journal_path(o.truth, "--ground-truth"); }
    else if (arg == "--output") { o.output = take_val(i, arg); assert_no_journal_path(o.output, "--output"); }
    else if (arg == "--centroids") { o.centroids = take_val(i, arg); assert_no_journal_path(o.centroids, "--centroids"); }
    else if (arg == "--entry-ids") { o.entry_ids = take_val(i, arg); assert_no_journal_path(o.entry_ids, "--entry-ids"); }
    else if (arg == "--cluster-offsets") { o.cluster_offsets = take_val(i, arg); assert_no_journal_path(o.cluster_offsets, "--cluster-offsets"); }
    else if (arg == "--base-num-attrs") { o.base_num_attrs = take_val(i, arg); assert_no_journal_path(o.base_num_attrs, "--base-num-attrs"); }
    else if (arg == "--query-ranges") { o.query_ranges = take_val(i, arg); assert_no_journal_path(o.query_ranges, "--query-ranges"); }
    else if (arg == "--query-dnf") { o.query_dnf = take_val(i, arg); assert_no_journal_path(o.query_dnf, "--query-dnf"); }
    else if (arg == "--region-offsets") { o.region_offsets = take_val(i, arg); assert_no_journal_path(o.region_offsets, "--region-offsets"); }
    else if (arg == "--region-members") { o.region_members = take_val(i, arg); assert_no_journal_path(o.region_members, "--region-members"); }
    else if (arg == "--region-tile-row-offsets") { o.region_tile_row_offsets = take_val(i, arg); assert_no_journal_path(o.region_tile_row_offsets, "--region-tile-row-offsets"); }
    else if (arg == "--seed-view-map") { o.seed_view_map = take_val(i, arg); assert_no_journal_path(o.seed_view_map, "--seed-view-map"); }
    else if (arg == "--dump-routed-seeds") o.dump_routed_seeds = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--local-exact-masks") o.local_exact_masks = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--twohop-feature-cache") { o.twohop_feature_cache = take_val(i, arg); assert_no_journal_path(o.twohop_feature_cache, "--twohop-feature-cache"); }
    else if (arg == "--twohop-feature-order") o.twohop_feature_order = take_val(i, arg);
    else if (arg == "--region-layout") o.region_layout = take_val(i, arg);
    else if (arg == "--local-lookup") o.local_lookup = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--local-tile-budget") o.local_tile_budget = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--local-bridge-threshold") o.local_bridge_threshold = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--edge-bits") o.edge_bits = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--hop2-bloom") o.hop2_bloom = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--bridge-return-pruning") o.bridge_return_pruning = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--bridge-queue-compaction") o.bridge_queue_compaction = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--bridge-empty-pruning") o.bridge_empty_pruning = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--bridge-visit-trace") o.bridge_visit_trace = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--bridge-position-masks") o.bridge_position_masks = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--bridge-mask-attribute-major") o.bridge_mask_attribute_major = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--bridge-mask-budget-mib") o.bridge_mask_budget_mib = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--hop2-group-size") o.hop2_group_size = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--filter-mode") o.filter_mode = take_val(i, arg);
    else if (arg == "--cat-mode") o.cat_mode = take_val(i, arg);
    else if (arg == "--run-name") o.run_name = take_val(i, arg);
    else if (arg == "--seed-mode") o.seed_mode = take_val(i, arg);
    else if (arg == "--timing-mode") o.timing_mode = take_val(i, arg);
    else if (arg == "--arm-id") o.arm_id = take_val(i, arg);
    else if (arg == "--protocol-sha256") o.protocol_sha256 = parse_strict_sha256_hex(take_val(i, arg), arg);
    else if (arg == "--build-manifest") { o.build_manifest = take_val(i, arg); assert_no_journal_path(o.build_manifest, "--build-manifest"); }
    else if (arg == "--expected-build-manifest-sha256") o.expected_build_manifest_sha256 = parse_strict_sha256_hex(take_val(i, arg), arg);
    else if (arg == "--block-id") { o.block_id = parse_strict_i64(take_val(i, arg), arg); o.has_block_id = true; }
    else if (arg == "--inspect-runtime-only") { take_bool_flag(arg); o.inspect_runtime_only = true; }
    else if (arg == "--queries") o.queries = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--itopk") o.itopk = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--cap") o.cap = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--search-width") o.search_width = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--budget") o.budget = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--threshold") o.threshold = parse_strict_float(take_val(i, arg), arg);
    else if (arg == "--warmup") o.warmup = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--repetitions") o.repetitions = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--hash-bitlen") o.hash_bitlen = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--batch-size") o.batch_size = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--seed-pickup") o.seed_pickup = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--parent-rank-cap") o.parent_rank_cap = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--seed-tag-probes") o.seed_tag_probes = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--persistent-workers") o.persistent_workers = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--bridge-caps") o.bridge_caps = parse_strict_bridge_caps(take_val(i, arg), arg);
    else if (arg == "--parent-fanout") o.parent_fanout = parse_strict_bridge_caps(take_val(i, arg), arg);
    else if (arg == "--ordered-bridge-queue") o.ordered_bridge_queue = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--deficit-scale") o.deficit_scale = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--emit-cap") o.emit_cap = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--emit-early") o.emit_early = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--emit-late") o.emit_late = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--budget-early") o.budget_early = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--budget-late") o.budget_late = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--iter-split") o.iter_split = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--rank-split") o.rank_split = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--hard-wave-clamp") o.hard_wave_clamp = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--adaptive-stop-tmin") o.adaptive_stop_tmin = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--adaptive-stop-patience") o.adaptive_stop_patience = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--adaptive-stop-ratio") o.adaptive_stop_ratio = parse_strict_float(take_val(i, arg), arg);
    else if (arg == "--online-query-schedule") o.online_query_schedule = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--strict-unsorted-queries") o.strict_unsorted_queries = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--dynamic-w-early") o.dynamic_w_early = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--dynamic-w-split") o.dynamic_w_split = parse_strict_u32(take_val(i, arg), arg);
    else if (arg == "--sig-mode") o.sig_mode = parse_strict_u32(take_val(i, arg), arg);
    else if (arm.compiled_trace_enabled && arg == "--query-id-offset") o.query_id_offset = parse_strict_u32(take_val(i, arg), arg);
    else if (arm.compiled_trace_enabled && arg == "--seeds-file") { o.seeds_file = take_val(i, arg); assert_no_journal_path(o.seeds_file, "--seeds-file"); }
    else if (arm.compiled_trace_enabled && arg == "--num-seeds") { o.num_seeds_override = parse_strict_u32(take_val(i, arg), arg); o.has_num_seeds_override = true; }
    else if (arm.compiled_trace_enabled && arg == "--allow-noncanonical-shapes") { take_bool_flag(arg); o.allow_noncanonical_shapes = true; }
    else {
      throw std::runtime_error("Unknown or unsupported CLI flag: " + arg);
    }
  }

  if (o.output.empty()) throw std::runtime_error("Missing required --output directory");
  assert_no_journal_path(o.output, "--output");
  o.output = normalize_output_dir_path(o.output);
  assert_output_dir_not_present(o.output);

  if (o.seed_mode.empty()) {
    o.seed_mode = arm.compiled_guidance_enabled ? "guided" : "none";
  }
  if (o.arm_id.empty()) {
    o.arm_id = arm.binary_arm;
  }

  if (o.seed_mode != "none" && o.seed_mode != "guided") {
    throw std::runtime_error("Missing or invalid --seed-mode (must be 'none' or 'guided'): " + o.seed_mode);
  }

  if (!arm.compiled_trace_enabled) {
    if (!arm.compiled_guidance_enabled && o.seed_mode != "none") {
      throw std::runtime_error("Baseline binary (arm A) only accepts --seed-mode none, got " + o.seed_mode);
    }
    if (arm.compiled_guidance_enabled && o.seed_mode != "guided") {
      throw std::runtime_error("Guided binary (arm B) only accepts --seed-mode guided, got " + o.seed_mode);
    }
    if (!arm.compiled_guidance_enabled && (!o.centroids.empty() || !o.entry_ids.empty() || !o.cluster_offsets.empty())) {
      throw std::runtime_error("Baseline binary (arm A) does not accept --centroids, --entry-ids, or --cluster-offsets");
    }
  }

  if (o.filter_mode != "generic" && o.filter_mode != "legacy") {
    throw std::runtime_error("Invalid --filter-mode (must be 'generic' or 'legacy'): " + o.filter_mode);
  }
  if (o.cat_mode != "and" && o.cat_mode != "or") {
    throw std::runtime_error("Invalid --cat-mode (must be 'and' or 'or'): " + o.cat_mode);
  }
  if (o.region_layout != "none" && o.region_layout != "geometry" && o.region_layout != "feature") {
    throw std::runtime_error("--region-layout must be none, geometry, or feature");
  }
  if (o.local_lookup > 1u) throw std::runtime_error("--local-lookup must be 0 or 1");
  if (o.local_bridge_threshold > 32u) throw std::runtime_error("--local-bridge-threshold must be in [0, 32]");
  if (o.dump_routed_seeds > 1u) throw std::runtime_error("--dump-routed-seeds must be 0 or 1");
  if (o.local_exact_masks > 1u || (o.local_exact_masks != 0u &&
      (o.local_lookup == 0u || o.filter_mode != "generic"))) {
    throw std::runtime_error("--local-exact-masks requires generic filtering and --local-lookup 1");
  }
  if (!o.seed_view_map.empty() && (o.filter_mode != "generic" ||
      o.cluster_offsets.empty() || o.seed_mode != "guided" || !o.seeds_file.empty())) {
    throw std::runtime_error("--seed-view-map requires online generic guidance with --cluster-offsets");
  }
  if (o.local_tile_budget == 0u || o.local_tile_budget > 64u) {
    throw std::runtime_error("--local-tile-budget must be in [1, 64]");
  }
  if (o.region_layout == "none" && (!o.region_offsets.empty() || !o.region_members.empty() ||
                                     !o.region_tile_row_offsets.empty() || o.local_lookup != 0u)) {
    throw std::runtime_error("Region files and local lookup require --region-layout geometry or feature");
  }
  if (o.region_layout != "none" && (o.region_offsets.empty() || o.region_members.empty())) {
    throw std::runtime_error("A region layout requires --region-offsets and --region-members");
  }
  if (o.query_dnf.empty() && (o.base_num_attrs.empty() != o.query_ranges.empty())) {
    throw std::runtime_error("--base-num-attrs and --query-ranges must be supplied together (unless --query-dnf is used)");
  }
  if (o.edge_bits != 32u && o.edge_bits != 64u) {
    throw std::runtime_error("--edge-bits must be 32 or 64");
  }
  if (o.hop2_bloom > 1u) {
    throw std::runtime_error("--hop2-bloom must be 0 or 1");
  }
  if (o.bridge_queue_compaction > 2u || (o.bridge_queue_compaction != 0u &&
      (!NAVIX_BRIDGE_QUEUE_COMPACTION || o.bridge_return_pruning == 0u))) {
    throw std::runtime_error("Bridge queue compaction requires search_b_compact and --bridge-return-pruning 1");
  }
  if (o.bridge_return_pruning > 1u || (o.bridge_return_pruning != 0u &&
      (!NAVIX_BRIDGE_RETURN_PRUNING || o.filter_mode != "generic" ||
       o.region_layout != "none" || !o.twohop_feature_cache.empty()))) {
    throw std::runtime_error("Return pruning requires search_b_return, generic predicates and the unrestricted graph");
  }
  if (o.bridge_empty_pruning > 1u || o.bridge_visit_trace > 1u) {
    throw std::runtime_error("Bridge empty pruning and visit tracing accept 0 or 1");
  }
  if (o.bridge_empty_pruning != 0u &&
      (!NAVIX_BRIDGE_EMPTY_ONLY || o.filter_mode != "generic")) {
    throw std::runtime_error("Empty-row pruning requires search_b_empty and generic predicates");
  }
  if (o.bridge_visit_trace != 0u &&
      (!NAVIX_BRIDGE_VISIT_TRACE || o.filter_mode != "generic" || o.search_width != 4u ||
       o.edge_bits != 32u || o.cap == 0u || o.cap > 256u)) {
    throw std::runtime_error("Bridge tracing requires search_b_bridge_trace, generic predicates, width 4, 32-bit edges, and cap 1..256");
  }
  if (o.bridge_mask_attribute_major > 1u) {
    throw std::runtime_error("--bridge-mask-attribute-major must be 0 or 1");
  }
  if (o.bridge_position_masks > 2u) {
    throw std::runtime_error("--bridge-position-masks must be 0, 1, or 2");
  }
  if (o.bridge_position_masks != 0u &&
      (!NAVIX_BRIDGE_POSITION_MASKS || o.filter_mode != "generic")) {
    throw std::runtime_error("Bridge position masks require search_b_masks and generic predicates");
  }
  if (o.hop2_group_size != 0u && o.hop2_group_size != 4u &&
      o.hop2_group_size != 8u && o.hop2_group_size != 16u) {
    throw std::runtime_error("--hop2-group-size must be 0, 4, 8, or 16");
  }
  if (!o.twohop_feature_cache.empty() && o.filter_mode != "generic") {
    throw std::runtime_error("--twohop-feature-cache requires --filter-mode generic");
  }
  if (o.twohop_feature_order != "feature" && o.twohop_feature_order != "path") {
    throw std::runtime_error("--twohop-feature-order must be 'feature' or 'path'");
  }
  if (!o.twohop_feature_cache.empty() &&
      (o.region_layout != "none" || o.local_lookup != 0u || o.hop2_bloom != 0u ||
       o.hop2_group_size != 0u || o.bridge_position_masks != 0u)) {
    throw std::runtime_error(
        "--twohop-feature-cache cannot be combined with region lookup or bridge summaries");
  }
  if (o.filter_mode == "legacy" && (!o.base_num_attrs.empty() || !o.cluster_offsets.empty() || !o.query_dnf.empty() || o.edge_bits == 64u || o.hop2_bloom != 0u || o.hop2_group_size != 0u)) {
    throw std::runtime_error("--base-num-attrs, --cluster-offsets, --query-dnf, --edge-bits 64, --hop2-bloom 1, and --hop2-group-size require --filter-mode generic");
  }
  if (!o.entry_ids.empty() && !o.cluster_offsets.empty()) {
    throw std::runtime_error("--entry-ids and --cluster-offsets are mutually exclusive");
  }

  if (o.timing_mode != "complete-batch" && o.timing_mode != "original-search") {
    throw std::runtime_error("Invalid --timing-mode (must be 'complete-batch' or 'original-search'): " + o.timing_mode);
  }
  if ((arm.compiled_guidance_enabled || arm.compiled_trace_enabled) && o.timing_mode == "original-search") {
    throw std::runtime_error("Only baseline arm A supports calibration --timing-mode original-search");
  }

  if (o.online_query_schedule > 1u) {
    throw std::runtime_error("--online-query-schedule must be 0 or 1");
  }
  if (o.strict_unsorted_queries > 1u) {
    throw std::runtime_error("--strict-unsorted-queries must be 0 or 1");
  }
  if (o.strict_unsorted_queries != 0u && o.online_query_schedule != 0u) {
    throw std::runtime_error("--strict-unsorted-queries 1 forbids --online-query-schedule != 0");
  }
  if (o.ordered_bridge_queue > 1u) {
    throw std::runtime_error("--ordered-bridge-queue must be 0 or 1");
  }
  if (o.sig_mode > 2u) {
    throw std::runtime_error("--sig-mode must be 0, 1, or 2");
  }
  if (!arm_has_shared_correction(arm) && o.sig_mode != 0u) {
    throw std::runtime_error("Anchor protocol requires --sig-mode 0");
  }
#if !(NAVIX_PACKED12_TAG_SIG || NAVIX_PACKED11_TAG_SIG)
  if (o.sig_mode != 0u) {
    throw std::runtime_error("--sig-mode != 0 requires NAVIX_PACKED12_TAG_SIG or NAVIX_PACKED11_TAG_SIG");
  }
#endif
  if (arm_has_shared_correction(arm)) {
    if (o.hash_bitlen < 11u || o.hash_bitlen > 16u) {
      throw std::runtime_error("Corrected A/B requires --hash-bitlen in [11, 16]");
    }
  } else if (o.hash_bitlen != NAVIX_HASH_BITLEN) {
    throw std::runtime_error("hash_bitlen CLI arg does not match compile-time NAVIX_HASH_BITLEN");
  }
  o.effective_sig_flags = (o.sig_mode >= 1u) ? 1u : 0u;
  for (uint32_t c : o.bridge_caps) {
    if (c > 32u) {
      throw std::runtime_error("--bridge-caps values must be in [0, 32]");
    }
  }
  for (uint32_t f : o.parent_fanout) {
    if (f > 32u) {
      throw std::runtime_error("--parent-fanout values must be in [0, 32]");
    }
  }
  if (o.online_query_schedule != 0u) {
    if (!arm.compiled_guidance_enabled || o.seed_mode != "guided" || !o.seeds_file.empty()) {
      throw std::runtime_error("--online-query-schedule 1 requires Arm B with routed --seed-mode guided");
    }
  }

  if (o.inspect_runtime_only) {
    if (seen.count("--timing-mode") || seen.count("--queries") || seen.count("--dataset") || seen.count("--index") ||
        seen.count("--centroids") || seen.count("--entry-ids") || seen.count("--seeds-file") ||
        seen.count("--num-seeds") || seen.count("--parent-rank-cap") ||
        seen.count("--build-manifest") || seen.count("--expected-build-manifest-sha256")) {
      throw std::runtime_error("--inspect-runtime-only cannot be combined with search run flags");
    }
    return o;
  }

  if (!seen.count("--timing-mode")) throw std::runtime_error("Missing required --timing-mode");
  if (!o.has_block_id || o.block_id < 0) throw std::runtime_error("Missing or negative required --block-id");
  if (o.arm_id.empty()) throw std::runtime_error("Missing required --arm-id");
  if (o.protocol_sha256.empty()) throw std::runtime_error("Missing required --protocol-sha256");

  if (!arm.compiled_trace_enabled) {
    const bool has_guided_table = !o.entry_ids.empty() || !o.cluster_offsets.empty();
    if (o.seed_mode == "guided" && (o.centroids.empty() || !has_guided_table)) {
      throw std::runtime_error("--seed-mode guided requires --centroids and either --cluster-offsets or --entry-ids");
    }
    if (o.seed_mode == "none" && (!o.centroids.empty() || has_guided_table)) {
      throw std::runtime_error("--seed-mode none does not accept --centroids, --entry-ids, or --cluster-offsets");
    }
  } else {
    const bool has_guided_table = !o.entry_ids.empty() || !o.cluster_offsets.empty();
    if (o.seed_mode == "none") {
      if (!o.seeds_file.empty()) {
        throw std::runtime_error("--seed-mode none does not accept --seeds-file");
      }
      if (!o.centroids.empty() || has_guided_table) {
        throw std::runtime_error("--seed-mode none does not accept --centroids, --entry-ids, or --cluster-offsets");
      }
      if (o.has_num_seeds_override && o.num_seeds_override != 0u) {
        throw std::runtime_error("--seed-mode none requires num_seeds=0 (or omit --num-seeds)");
      }
    } else {
      if (!o.seeds_file.empty()) {
        if (!o.centroids.empty() || has_guided_table) {
          throw std::runtime_error("--seeds-file cannot be combined with --centroids, --entry-ids, or --cluster-offsets");
        }
        if (o.has_num_seeds_override && o.num_seeds_override != kGuidedSeedStride) {
          throw std::runtime_error("Manual --seeds-file rows retain fixed stride --num-seeds 32");
        }
      } else {
        if (o.centroids.empty() || !has_guided_table) {
          throw std::runtime_error("--seed-mode guided requires either --seeds-file or (--centroids and --cluster-offsets/--entry-ids)");
        }
        if (o.has_num_seeds_override && o.num_seeds_override != kGuidedSeedStride) {
          throw std::runtime_error("Routed --seed-mode guided retains fixed stride --num-seeds 32");
        }
      }
    }
  }

  if (o.persistent_workers == 0u || o.persistent_workers > 2048u) {
    throw std::runtime_error("persistent_workers must be in [1, 2048]; workers=0 is disabled");
  }
  if (o.queries > 0u && o.batch_size < 1u) {
    throw std::runtime_error("batch_size must be >= 1 when queries > 0");
  }
  if (o.queries > 0u && o.repetitions < 1u) {
    throw std::runtime_error("repetitions must be >= 1 when queries > 0");
  }
  if (o.parent_rank_cap < 10u || o.parent_rank_cap > 64u) {
    throw std::runtime_error("parent_rank_cap must be in [10, 64]");
  }
  if (!arm.compiled_trace_enabled && !arm_has_shared_correction(arm) && o.parent_rank_cap != 64u) {
    throw std::runtime_error("Unpatched native A/B requires --parent-rank-cap 64");
  }

  if (!arm.compiled_trace_enabled) {
    if (arm_has_shared_correction(arm)) {
      if (o.itopk != 32u && o.itopk != 48u && o.itopk != 64u) {
        throw std::runtime_error("Corrected A/B requires --itopk in {32, 48, 64}");
      }
    } else {
      if (o.itopk != 64u) throw std::runtime_error("Anchor protocol requires --itopk 64 on native A/B");
    }
    if (o.cap != 16u && o.cap != 24u && o.cap != 32u) {
      throw std::runtime_error("Native A/B supports only protocol --cap grid {16, 24, 32}");
    }
    if (arm_has_shared_correction(arm)) {
      if (o.search_width != 4u && o.search_width != 6u && o.search_width != 8u) {
        throw std::runtime_error("Corrected A/B requires --search-width in {4, 6, 8}");
      }
    } else {
      if (o.search_width != 4u) throw std::runtime_error("Anchor protocol requires --search-width 4");
    }
    if (o.budget != 32u) throw std::runtime_error("Anchor protocol requires --budget 32");
    if (std::fabs(o.threshold - 0.4f) > 1e-6f) throw std::runtime_error("Anchor protocol requires --threshold 0.4");
    if (arm_has_shared_correction(arm)) {
      if (!seen.count("--seed-pickup") && o.seed_pickup > o.itopk) {
        o.seed_pickup = o.itopk;
      }
      if (o.seed_pickup != 32u && o.seed_pickup != 48u && o.seed_pickup != 64u) {
        throw std::runtime_error("Corrected A/B requires --seed-pickup in {32, 48, 64}");
      }
      if (o.seed_pickup > o.itopk) {
        throw std::runtime_error("Corrected A/B requires --seed-pickup <= --itopk");
      }
    } else {
      if (o.seed_pickup != 64u) throw std::runtime_error("Anchor protocol requires --seed-pickup 64");
    }
    if (o.seed_tag_probes != 16u) throw std::runtime_error("Anchor protocol requires --seed-tag-probes 16");
    if (o.persistent_workers != 504u) throw std::runtime_error("Anchor protocol requires --persistent-workers 504");
    if (arm_has_shared_correction(arm)) {
      if (o.emit_cap < 32u || o.emit_cap > 128u) {
        throw std::runtime_error("Corrected A/B requires --emit-cap in [32, 128]");
      }
      if (o.emit_early < 16u || o.emit_early > 128u) {
        throw std::runtime_error("Corrected A/B requires --emit-early in [16, 128]");
      }
      if (o.emit_late < 16u || o.emit_late > 128u) {
        throw std::runtime_error("Corrected A/B requires --emit-late in [16, 128]");
      }
      if (o.deficit_scale != 0u || o.budget_early != 32u || o.budget_late != 32u ||
          o.iter_split != 6u || o.rank_split != 10u || o.hard_wave_clamp != 0u) {
        throw std::runtime_error("Adaptive/bridge settings must match frozen H_persist504 anchor config on native A/B");
      }
    } else {
      if (o.bridge_caps != std::array<uint32_t, 4>{32u, 32u, 32u, 32u}) {
        throw std::runtime_error("Anchor protocol requires --bridge-caps 32,32,32,32");
      }
      if (o.parent_fanout != std::array<uint32_t, 4>{32u, 32u, 32u, 32u}) {
        throw std::runtime_error("Anchor protocol requires --parent-fanout 32,32,32,32");
      }
      if (o.ordered_bridge_queue != 0u) {
        throw std::runtime_error("Anchor protocol requires --ordered-bridge-queue 0");
      }
      if (o.deficit_scale != 0u || o.emit_cap != 76u || o.emit_early != 76u || o.emit_late != 60u ||
          o.budget_early != 32u || o.budget_late != 32u || o.iter_split != 6u || o.rank_split != 10u ||
          o.hard_wave_clamp != 0u) {
        throw std::runtime_error("Adaptive/bridge settings must match frozen H_persist504 anchor config on native A/B");
      }
    }
  } else {
    if (o.itopk != 64u) throw std::runtime_error("Trace endpoint supports --itopk 64 only");
    if (o.cap < 1u || o.cap > 256u) throw std::runtime_error("Trace --cap out of range [1, 256]");
    if (o.search_width != 4u && o.search_width != 6u && o.search_width != 8u) {
      throw std::runtime_error("Trace --search-width must be in {4, 6, 8}");
    }
    if (o.emit_cap < 32u || o.emit_cap > 128u) {
      throw std::runtime_error("Trace --emit-cap must be in [32, 128]");
    }
    if (o.seed_pickup != 64u) {
      throw std::runtime_error("Trace endpoint requires fixed --seed-pickup 64 matching 64-slot trace storage");
    }
  }

  return o;
}

// Serial scratch ownership guard forbidding concurrent overlapping reuse of mutable device scratch.
class SerialRequestGuard {
 public:
  explicit SerialRequestGuard(std::atomic<bool>& active_flag) : flag_(active_flag) {
    bool expected = false;
    if (!flag_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
      throw std::logic_error("Overlapping concurrent reuse of serial GPU scratch owner rejected");
    }
  }
  ~SerialRequestGuard() { flag_.store(false, std::memory_order_release); }
  SerialRequestGuard(const SerialRequestGuard&) = delete;
  SerialRequestGuard& operator=(const SerialRequestGuard&) = delete;

 private:
  std::atomic<bool>& flag_;
};

inline std::vector<std::pair<std::string, std::string>> collect_nonsecret_env() {
  static constexpr const char* kKeys[] = {
      "PATH", "LD_LIBRARY_PATH", "CUDA_HOME", "CUDA_PATH", "CUDA_VISIBLE_DEVICES",
      "CONDA_PREFIX", "CONDA_DEFAULT_ENV", "VIRTUAL_ENV", "HOME", "LANG", "LC_ALL", "PYTHONPATH",
  };
  std::vector<std::pair<std::string, std::string>> items;
  for (const char* k : kKeys) {
    const char* v = std::getenv(k);
    if (v != nullptr) {
      items.emplace_back(std::string(k), std::string(v));
    }
  }
  return items;
}

inline std::string build_effective_config_json(
    const SearchOptions& o,
    const ArmCompileConfig& arm,
    uint32_t actual_num_seeds) {
  const std::string seed_source_mode =
      (o.seed_mode == "none") ? "null_none" : (!o.seeds_file.empty() ? "manual_seeds_file" : "routed_centroids");
  const std::string ep_label = arm_effective_endpoint_label(arm);
  const std::string sc_id = arm_has_shared_correction(arm) ? std::string(arm.shared_correction_id) : std::string("");
  const bool orig_a_eq = arm_effective_original_a_equivalent(arm);
  const std::string pa_id = (arm_has_shared_correction(arm) && arm.protocol_amendment_id != nullptr)
      ? std::string(arm.protocol_amendment_id)
      : std::string("");
  const std::string pa_sha = (arm_has_shared_correction(arm) && arm.protocol_amendment_sha256 != nullptr)
      ? std::string(arm.protocol_amendment_sha256)
      : std::string("");
  std::ostringstream js;
  js << "{\n"
     << "    \"binary_arm\": \"" << json_escape(arm.binary_arm) << "\",\n"
     << "    \"endpoint_label\": \"" << json_escape(ep_label) << "\",\n"
     << "    \"shared_correction_id\": " << (sc_id.empty() ? "null" : ("\"" + json_escape(sc_id) + "\"")) << ",\n"
     << "    \"original_a_equivalent\": " << (orig_a_eq ? "true" : "false") << ",\n"
     << "    \"protocol_amendment_id\": " << (pa_id.empty() ? "null" : ("\"" + json_escape(pa_id) + "\"")) << ",\n"
     << "    \"protocol_amendment_sha256\": " << (pa_sha.empty() ? "null" : ("\"" + json_escape(pa_sha) + "\"")) << ",\n"
     << "    \"compiled_guidance_enabled\": " << (arm.compiled_guidance_enabled ? "true" : "false") << ",\n"
     << "    \"compiled_trace_enabled\": " << (arm.compiled_trace_enabled ? "true" : "false") << ",\n"
     << "    \"compiled_seed_stride\": " << arm.compiled_seed_stride << ",\n"
     << "    \"actual_num_seeds\": " << actual_num_seeds << ",\n"
     << "    \"seed_mode\": \"" << json_escape(o.seed_mode) << "\",\n"
     << "    \"seed_source_mode\": \"" << seed_source_mode << "\",\n"
     << "    \"timing_mode\": \"" << json_escape(o.timing_mode) << "\",\n"
     << "    \"dataset\": \"" << json_escape(o.dataset.string()) << "\",\n"
     << "    \"index\": \"" << json_escape(o.index.string()) << "\",\n"
     << "    \"ground_truth\": \"" << json_escape(o.truth.string()) << "\",\n"
     << "    \"centroids\": " << (o.centroids.empty() ? "null" : ("\"" + json_escape(o.centroids.string()) + "\"")) << ",\n"
     << "    \"entry_ids\": " << (o.entry_ids.empty() ? "null" : ("\"" + json_escape(o.entry_ids.string()) + "\"")) << ",\n"
     << "    \"cluster_offsets\": " << (o.cluster_offsets.empty() ? "null" : ("\"" + json_escape(o.cluster_offsets.string()) + "\"")) << ",\n"
     << "    \"base_num_attrs\": " << (o.base_num_attrs.empty() ? "null" : ("\"" + json_escape(o.base_num_attrs.string()) + "\"")) << ",\n"
     << "    \"query_ranges\": " << (o.query_ranges.empty() ? "null" : ("\"" + json_escape(o.query_ranges.string()) + "\"")) << ",\n"
     << "    \"query_dnf\": " << (o.query_dnf.empty() ? "null" : ("\"" + json_escape(o.query_dnf.string()) + "\"")) << ",\n"
     << "    \"edge_bits\": " << o.edge_bits << ",\n"
     << "    \"hop2_bloom\": " << o.hop2_bloom << ",\n"
     << "    \"hop2_group_size\": " << o.hop2_group_size << ",\n"
     << "    \"bridge_empty_pruning\": " << o.bridge_empty_pruning << ",\n"
     << "    \"bridge_return_pruning\": " << o.bridge_return_pruning << ",\n"
     << "    \"bridge_queue_compaction\": " << o.bridge_queue_compaction << ",\n"
     << "    \"bridge_visit_trace\": " << o.bridge_visit_trace << ",\n"
     << "    \"bridge_position_masks\": " << o.bridge_position_masks << ",\n"
     << "    \"bridge_mask_budget_mib\": " << o.bridge_mask_budget_mib << ",\n"
     << "    \"bridge_mask_attribute_major\": " << o.bridge_mask_attribute_major << ",\n"
     << "    \"twohop_feature_cache\": " << (o.twohop_feature_cache.empty() ? "null" : ("\"" + json_escape(o.twohop_feature_cache.string()) + "\"")) << ",\n"
     << "    \"twohop_feature_order\": \"" << json_escape(o.twohop_feature_order) << "\",\n"
     << "    \"filter_mode\": \"" << json_escape(o.filter_mode) << "\",\n"
     << "    \"cat_mode\": \"" << json_escape(o.cat_mode) << "\",\n"
     << "    \"generic_seed_gather\": " << (!o.cluster_offsets.empty() ? "true" : "false") << ",\n"
     << "    \"seeds_file\": " << (o.seeds_file.empty() ? "null" : ("\"" + json_escape(o.seeds_file.string()) + "\"")) << ",\n"
     << "    \"queries\": " << o.queries << ",\n"
     << "    \"query_id_offset\": " << o.query_id_offset << ",\n"
     << "    \"batch_size\": " << o.batch_size << ",\n"
     << "    \"topk\": 10,\n"
     << "    \"graph_degree\": 32,\n"
     << "    \"itopk\": " << o.itopk << ",\n"
     << "    \"cap\": " << o.cap << ",\n"
     << "    \"search_width\": " << o.search_width << ",\n"
     << "    \"budget\": " << o.budget << ",\n"
     << "    \"threshold\": " << std::setprecision(9) << o.threshold << ",\n"
     << "    \"warmup\": " << o.warmup << ",\n"
     << "    \"repetitions\": " << o.repetitions << ",\n"
     << "    \"hash_bitlen\": " << o.hash_bitlen << ",\n"
     << "    \"seed_pickup\": " << o.seed_pickup << ",\n"
     << "    \"parent_rank_cap\": " << o.parent_rank_cap << ",\n"
     << "    \"seed_tag_probes\": " << o.seed_tag_probes << ",\n"
     << "    \"persistent_workers\": " << o.persistent_workers << ",\n"
     << "    \"bridge_caps\": [" << o.bridge_caps[0] << ", " << o.bridge_caps[1] << ", " << o.bridge_caps[2] << ", " << o.bridge_caps[3] << "],\n"
     << "    \"parent_fanout\": [" << o.parent_fanout[0] << ", " << o.parent_fanout[1] << ", " << o.parent_fanout[2] << ", " << o.parent_fanout[3] << "],\n"
     << "    \"ordered_bridge_queue\": " << o.ordered_bridge_queue << ",\n"
     << "    \"deficit_scale\": " << o.deficit_scale << ",\n"
     << "    \"emit_cap\": " << o.emit_cap << ",\n"
     << "    \"emit_early\": " << o.emit_early << ",\n"
     << "    \"emit_late\": " << o.emit_late << ",\n"
     << "    \"budget_early\": " << o.budget_early << ",\n"
     << "    \"budget_late\": " << o.budget_late << ",\n"
     << "    \"iter_split\": " << o.iter_split << ",\n"
     << "    \"rank_split\": " << o.rank_split << ",\n"
     << "    \"hard_wave_clamp\": " << o.hard_wave_clamp << ",\n"
     << "    \"online_query_schedule\": " << o.online_query_schedule << ",\n"
     << "    \"strict_unsorted_queries\": " << o.strict_unsorted_queries << ",\n"
     << "    \"sorted_qids_ptr_null\": " << (o.online_query_schedule == 0u ? "true" : "false") << ",\n"
     << "    \"sig_mode\": " << o.sig_mode << ",\n"
     << "    \"effective_sig_flags\": " << o.effective_sig_flags << ",\n"
     << "    \"compiled_navix_macros\": {\n"
     << "      \"NAVIX_ENABLED\": " << NAVIX_ENABLED << ",\n"
     << "      \"NAVIX_STEP\": " << NAVIX_STEP << ",\n"
     << "      \"NAVIX_DIAGNOSTIC\": " << NAVIX_DIAGNOSTIC << ",\n"
     << "      \"NAVIX_HOIST_TAG_BASE\": " << NAVIX_HOIST_TAG_BASE << ",\n"
     << "      \"NAVIX_PACKED11_TAG_SIG\": " << NAVIX_PACKED11_TAG_SIG << ",\n"
     << "      \"NAVIX_PACKED12_TAG_SIG\": " << NAVIX_PACKED12_TAG_SIG << ",\n"
     << "      \"NAVIX_TOP_M_CUTOFF\": " << NAVIX_TOP_M_CUTOFF << ",\n"
     << "      \"NAVIX_ADAPTIVE_BUDGET\": " << NAVIX_ADAPTIVE_BUDGET << ",\n"
     << "      \"NAVIX_FAST_SORT_BARRIERS\": " << NAVIX_FAST_SORT_BARRIERS << ",\n"
     << "      \"NAVIX_FUSED_STAGE_BC\": " << NAVIX_FUSED_STAGE_BC << ",\n"
     << "      \"NAVIX_STAGE_D_OPT\": " << NAVIX_STAGE_D_OPT << ",\n"
     << "      \"NAVIX_WARP_SYNC_OR\": " << NAVIX_WARP_SYNC_OR << ",\n"
     << "      \"NAVIX_INLINE_DISTANCE\": " << NAVIX_INLINE_DISTANCE << ",\n"
     << "      \"NAVIX_HASH_BITLEN\": " << NAVIX_HASH_BITLEN << ",\n"
     << "      \"NAVIX_PHASE_H\": " << NAVIX_PHASE_H << ",\n"
     << "      \"NAVIX_FAST_SORT_32\": " << NAVIX_FAST_SORT_32 << ",\n"
     << "      \"NAVIX_L1_VECTOR_LOADS\": " << NAVIX_L1_VECTOR_LOADS << ",\n"
     << "      \"NAVIX_GEN_VISITED_HASH\": " << NAVIX_GEN_VISITED_HASH << ",\n"
     << "      \"NAVIX_PERSISTENT_WORKERS\": " << NAVIX_PERSISTENT_WORKERS << "\n"
     << "    }\n"
     << "  }";
  return js.str();
}

inline void write_loaded_libs_json(std::ostringstream& js, const std::vector<LoadedLibraryInfo>& libs) {
  js << "{\n"
     << "    \"evidence_scope\": \"in_process_dl_iterate_phdr\",\n"
     << "    \"count\": " << libs.size() << ",\n"
     << "    \"libraries\": [\n";
  for (size_t i = 0; i < libs.size(); ++i) {
    const auto& l = libs[i];
    js << "      {\n"
       << "        \"dlpi_name\": \"" << json_escape(l.dlpi_name) << "\",\n"
       << "        \"resolved_path\": \"" << json_escape(l.resolved_path) << "\",\n"
       << "        \"base_addr_hex\": \"" << json_escape(l.base_addr_hex) << "\",\n"
       << "        \"on_disk\": " << (l.on_disk ? "true" : "false") << ",\n"
       << "        \"size_bytes\": " << l.size_bytes << ",\n"
       << "        \"sha256\": " << (l.sha256.empty() ? "null" : ("\"" + l.sha256 + "\"")) << "\n"
       << "      }" << (i + 1 < libs.size() ? "," : "") << "\n";
  }
  js << "    ]\n  }";
}

struct RuntimeOccupancyInfo {
  int active_ctas_per_sm = 0;
  int num_regs = 0;
  size_t static_shared_bytes = 0;
  size_t local_bytes = 0;
  int max_threads_per_block = 0;
  size_t dynamic_shared_bytes = 0;
};

template <typename KernelFn>
inline RuntimeOccupancyInfo query_kernel_runtime_occupancy(KernelFn kernel_fn, size_t dynamic_shared_bytes) {
  RuntimeOccupancyInfo info;
  info.dynamic_shared_bytes = dynamic_shared_bytes;
  cudaFuncAttributes attr{};
  cudaError_t e1 = cudaFuncGetAttributes(&attr, kernel_fn);
  if (e1 != cudaSuccess) {
    throw std::runtime_error(std::string("cudaFuncGetAttributes failed: ") + cudaGetErrorString(e1));
  }
  int active_blocks = 0;
  cudaError_t e2 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks, kernel_fn, 128, dynamic_shared_bytes);
  if (e2 != cudaSuccess) {
    throw std::runtime_error(std::string("cudaOccupancyMaxActiveBlocksPerMultiprocessor failed: ") + cudaGetErrorString(e2));
  }
  info.active_ctas_per_sm = active_blocks;
  info.num_regs = attr.numRegs;
  info.static_shared_bytes = attr.sharedSizeBytes;
  info.local_bytes = attr.localSizeBytes;
  info.max_threads_per_block = attr.maxThreadsPerBlock;
  return info;
}

struct RunProgressLedger {
  uint32_t actual_num_seeds = 0u;
  double load_host_ms = 0.0;
  bool has_load_host_ms = false;
  double setup_index_ms = 0.0;
  bool has_setup_index_ms = false;
  uint64_t extra_guidance_index_bytes = 0ULL;
  bool has_extra_guidance_index_bytes = false;
  uint64_t kernels_launched = 0ULL;
  uint32_t warmup_passes_completed = 0u;
  uint32_t measured_passes_completed = 0u;
};

struct RepTiming {
  uint32_t rep = 0;
  bool has_complete = false;
  double caller_ms = 0.0;
  double resident_ms = 0.0;
  bool has_orig = false;
  double orig_search_ms = 0.0;
};

inline void write_run_manifest_file(
    const fs::path& output_dir,
    int argc,
    char** argv,
    const std::string& start_utc,
    const SearchOptions& o,
    const ArmCompileConfig& arm,
    const FileDigest& exe_digest,
    const BoundBuildProvenance& build_provenance,
    const GpuDeviceInfo& gpu,
    const RuntimeOccupancyInfo& occ,
    const std::vector<LoadedLibraryInfo>& loaded_libs,
    const RunProgressLedger& progress,
    const std::string& completion_status,
    int return_code,
    const std::string& error_msg,
    const std::vector<FileDigest>& output_digests) {
  std::ostringstream js;
  const auto env_items = collect_nonsecret_env();
  js << "{\n"
     << "  \"schema_version\": \"g0_guided_seeds_run_v1\",\n"
     << "  \"completion_status\": \"" << json_escape(completion_status) << "\",\n"
     << "  \"return_code\": " << return_code << ",\n"
     << "  \"error\": " << (error_msg.empty() ? "null" : ("\"" + json_escape(error_msg) + "\"")) << ",\n"
     << "  \"start_utc\": \"" << json_escape(start_utc) << "\",\n"
     << "  \"end_utc\": \"" << json_escape(utc_now_iso()) << "\",\n"
     << "  \"pid\": " << static_cast<long long>(getpid()) << ",\n"
     << "  \"executable\": ";
  write_executable_digest_json(js, exe_digest);
  js << ",\n  \"build_provenance\": ";
  write_build_provenance_json(js, build_provenance);
  js << ",\n"
     << "  \"protocol_sha256\": " << (o.protocol_sha256.empty() ? "null" : ("\"" + json_escape(o.protocol_sha256) + "\"")) << ",\n"
     << "  \"block_id\": " << (o.has_block_id ? std::to_string(o.block_id) : "null") << ",\n"
     << "  \"arm_id\": " << (o.arm_id.empty() ? "null" : ("\"" + json_escape(o.arm_id) + "\"")) << ",\n"
     << "  \"cap\": " << o.cap << ",\n"
     << "  \"kernels_launched\": " << progress.kernels_launched << ",\n"
     << "  \"warmup_passes_completed\": " << progress.warmup_passes_completed << ",\n"
     << "  \"measured_passes_completed\": " << progress.measured_passes_completed << ",\n"
     << "  \"empty_batch\": " << (o.queries == 0u ? "true" : "false") << ",\n"
     << "  \"argv\": [";
  for (int i = 0; i < argc; ++i) {
    js << (i > 0 ? ", " : "") << "\"" << json_escape(argv[i]) << "\"";
  }
  js << "],\n  \"environment\": {\n";
  for (size_t i = 0; i < env_items.size(); ++i) {
    js << "    \"" << json_escape(env_items[i].first) << "\": \"" << json_escape(env_items[i].second) << "\""
       << (i + 1 < env_items.size() ? "," : "") << "\n";
  }
  js << "  },\n"
     << "  \"gpu\": {\n"
     << "    \"ordinal\": " << gpu.ordinal << ",\n"
     << "    \"name\": \"" << json_escape(gpu.name) << "\",\n"
     << "    \"uuid\": \"" << json_escape(gpu.uuid) << "\",\n"
     << "    \"sm_count\": " << gpu.sm_count << ",\n"
     << "    \"runtime_occupancy_entry_64_128\": {\n"
     << "      \"active_ctas_per_sm\": " << occ.active_ctas_per_sm << ",\n"
     << "      \"num_regs\": " << occ.num_regs << ",\n"
     << "      \"static_shared_bytes\": " << occ.static_shared_bytes << ",\n"
     << "      \"local_bytes\": " << occ.local_bytes << ",\n"
     << "      \"dynamic_shared_bytes\": " << occ.dynamic_shared_bytes << ",\n"
     << "      \"max_threads_per_block\": " << occ.max_threads_per_block << "\n"
     << "    }\n"
     << "  },\n"
     << "  \"loaded_libraries\": ";
  write_loaded_libs_json(js, loaded_libs);
  js << ",\n"
     << "  \"effective_config\": " << build_effective_config_json(o, arm, progress.actual_num_seeds) << ",\n"
     << "  \"setup_timings_ms\": {\n"
     << "    \"load_host_ms\": ";
  if (progress.has_load_host_ms) {
    js << std::fixed << std::setprecision(6) << progress.load_host_ms;
  } else {
    js << "null";
  }
  js << ",\n"
     << "    \"setup_index_ms\": ";
  if (progress.has_setup_index_ms) {
    js << std::fixed << std::setprecision(6) << progress.setup_index_ms;
  } else {
    js << "null";
  }
  js << ",\n"
     << "    \"extra_guidance_index_bytes\": ";
  if (progress.has_extra_guidance_index_bytes) {
    js << progress.extra_guidance_index_bytes;
  } else {
    js << "null";
  }
  js << "\n  },\n"
     << "  \"output_files\": {\n";
  for (size_t i = 0; i < output_digests.size(); ++i) {
    const auto& d = output_digests[i];
    const std::string fname = fs::path(d.path).filename().string();
    js << "    \"" << json_escape(fname) << "\": {\n"
       << "      \"path\": \"" << json_escape(d.path) << "\",\n"
       << "      \"size_bytes\": " << d.size_bytes << ",\n"
       << "      \"sha256\": \"" << d.sha256 << "\"\n"
       << "    }" << (i + 1 < output_digests.size() ? "," : "") << "\n";
  }
  js << "  }\n}\n";
  write_text_checked(output_dir / "run_manifest.json", js.str());
}

inline void write_timings_json_file(
    const fs::path& output_dir,
    const SearchOptions& o,
    const std::vector<RepTiming>& rep_timings,
    const std::vector<double>& caller_vec,
    const std::vector<double>& resident_vec,
    const std::vector<double>& orig_vec) {
  std::ostringstream ts;
  auto fmt_opt = [](bool ok, double val) -> std::string {
    if (!ok || !std::isfinite(val)) return "null";
    std::ostringstream s;
    s << std::setprecision(9) << val;
    return s.str();
  };
  const double med_caller = ordinary_median(caller_vec);
  const double med_resident = ordinary_median(resident_vec);
  const double med_orig = ordinary_median(orig_vec);
  const double caller_qps = (o.queries > 0 && std::isfinite(med_caller) && med_caller > 0.0) ? (o.queries * 1000.0 / med_caller) : std::numeric_limits<double>::quiet_NaN();
  const double resident_qps = (o.queries > 0 && std::isfinite(med_resident) && med_resident > 0.0) ? (o.queries * 1000.0 / med_resident) : std::numeric_limits<double>::quiet_NaN();
  const double orig_qps = (o.queries > 0 && std::isfinite(med_orig) && med_orig > 0.0) ? (o.queries * 1000.0 / med_orig) : std::numeric_limits<double>::quiet_NaN();

  ts << "{\n"
     << "  \"schema_version\": \"g0_guided_seeds_timings_v1\",\n"
     << "  \"run_name\": \"" << json_escape(o.run_name) << "\",\n"
     << "  \"arm_id\": \"" << json_escape(o.arm_id) << "\",\n"
     << "  \"block_id\": " << o.block_id << ",\n"
     << "  \"protocol_sha256\": \"" << json_escape(o.protocol_sha256) << "\",\n"
     << "  \"seed_mode\": \"" << json_escape(o.seed_mode) << "\",\n"
     << "  \"timing_mode\": \"" << json_escape(o.timing_mode) << "\",\n"
     << "  \"queries\": " << o.queries << ",\n"
     << "  \"warmup\": " << o.warmup << ",\n"
     << "  \"repetitions\": " << o.repetitions << ",\n"
     << "  \"cap\": " << o.cap << ",\n"
     << "  \"median_convention\": \"ordinary_even_length_average_of_middle_pair\",\n"
     << "  \"median_caller_batch_ms\": " << fmt_opt(!caller_vec.empty(), med_caller) << ",\n"
     << "  \"caller_batch_qps\": " << fmt_opt(std::isfinite(caller_qps), caller_qps) << ",\n"
     << "  \"median_resident_pipeline_ms\": " << fmt_opt(!resident_vec.empty(), med_resident) << ",\n"
     << "  \"resident_pipeline_qps\": " << fmt_opt(std::isfinite(resident_qps), resident_qps) << ",\n"
     << "  \"median_original_search_ms\": " << fmt_opt(!orig_vec.empty(), med_orig) << ",\n"
     << "  \"original_search_qps\": " << fmt_opt(std::isfinite(orig_qps), orig_qps) << ",\n"
     << "  \"repetitions_records\": [\n";
  for (size_t i = 0; i < rep_timings.size(); ++i) {
    const auto& rt = rep_timings[i];
    ts << "    {\"repetition\": " << rt.rep
       << ", \"caller_batch_ms\": " << fmt_opt(rt.has_complete, rt.caller_ms)
       << ", \"resident_pipeline_ms\": " << fmt_opt(rt.has_complete, rt.resident_ms)
       << ", \"original_search_ms\": " << fmt_opt(rt.has_orig, rt.orig_search_ms) << "}"
       << (i + 1 < rep_timings.size() ? "," : "") << "\n";
  }
  ts << "  ]\n}\n";
  write_text_checked(output_dir / "timings.json", ts.str());
}

inline bool build_tag_to_sig_table_and_annotate_graph(
    const std::vector<uint64_t>& h_base_masks,
    uint32_t n_base,
    std::array<uint32_t, kNumTags>& tag_to_sig_mask,
    std::vector<uint32_t>& h_graph,
    uint32_t sig_mode = 0u) {
  bool all_single_tag = true;
  std::array<uint32_t, kNumTags> base_tag_counts{};
  for (uint32_t id = 0; id < n_base; ++id) {
    uint64_t m = h_base_masks[id];
    if (__builtin_popcountll(m) > 1) {
      all_single_tag = false;
    }
    while (m != 0ULL) {
      uint32_t t = static_cast<uint32_t>(__builtin_ctzll(m));
      if (t < kNumTags) base_tag_counts[t]++;
      m &= (m - 1ULL);
    }
  }
  std::array<uint32_t, kNumTags> tag_order{};
  std::iota(tag_order.begin(), tag_order.end(), 0u);
  std::stable_sort(tag_order.begin(), tag_order.end(), [&](uint32_t a, uint32_t b) {
    return base_tag_counts[a] > base_tag_counts[b];
  });
  std::array<uint32_t, kNumTags> tag_sig12{};
  std::array<uint64_t, 12> bucket_loads{};
  if (sig_mode == 0u) {
    for (uint32_t t : tag_order) {
      uint32_t best_b = 0;
      for (uint32_t b = 1; b < 12; ++b) {
        if (bucket_loads[b] < bucket_loads[best_b]) best_b = b;
      }
      tag_sig12[t] = 1u << best_b;
      tag_to_sig_mask[t] = tag_sig12[t] << 20u;
      bucket_loads[best_b] += base_tag_counts[t];
    }
  } else {
    std::array<std::array<bool, 12>, 12> used_pair{};
    for (uint32_t t : tag_order) {
      uint32_t best_b1 = 0u;
      uint32_t best_b2 = 1u;
      uint64_t best_sum = std::numeric_limits<uint64_t>::max();
      uint64_t best_max = std::numeric_limits<uint64_t>::max();
      bool found = false;
      for (uint32_t b1 = 0u; b1 < 12u; ++b1) {
        for (uint32_t b2 = b1 + 1u; b2 < 12u; ++b2) {
          if (used_pair[b1][b2]) continue;
          const uint64_t sum_load = bucket_loads[b1] + bucket_loads[b2];
          const uint64_t max_load = std::max(bucket_loads[b1], bucket_loads[b2]);
          if (!found || sum_load < best_sum || (sum_load == best_sum && max_load < best_max)) {
            found = true;
            best_sum = sum_load;
            best_max = max_load;
            best_b1 = b1;
            best_b2 = b2;
          }
        }
      }
      if (!found) {
        throw std::runtime_error("Exceeded 66 distinct 2-of-12 tag signature pairs");
      }
      used_pair[best_b1][best_b2] = true;
      tag_sig12[t] = (1u << best_b1) | (1u << best_b2);
      tag_to_sig_mask[t] = tag_sig12[t] << 20u;
      bucket_loads[best_b1] += base_tag_counts[t];
      bucket_loads[best_b2] += base_tag_counts[t];
    }
  }
  std::vector<uint32_t> node_sig_shifted(n_base, 0u);
  for (uint32_t id = 0; id < n_base; ++id) {
    uint64_t m = h_base_masks[id];
    uint32_t sig12 = 0u;
    while (m != 0ULL) {
      uint32_t t = static_cast<uint32_t>(__builtin_ctzll(m));
      if (t < kNumTags) sig12 |= tag_sig12[t];
      m &= (m - 1ULL);
    }
    node_sig_shifted[id] = (sig12 & 0xFFFu) << 20u;
  }
  for (size_t e = 0; e < h_graph.size(); ++e) {
    const uint32_t raw_id = h_graph[e];
    if (raw_id < n_base) {
      h_graph[e] = raw_id | node_sig_shifted[raw_id];
    }
  }
  return all_single_tag;
}

inline void build_padded_tag_bitsets_and_global_tags(
    const std::vector<uint64_t>& h_base_masks,
    const std::vector<uint64_t>& h_query_masks,
    uint32_t n_base,
    uint32_t global_tag_rows,
    std::vector<uint32_t>& h_tag_bitsets,
    std::vector<uint32_t>& h_global_tags_u32) {
  h_tag_bitsets.assign(static_cast<size_t>(kNumTags) * kWordsPerTag, 0u);
  for (uint32_t id = 0; id < n_base; ++id) {
    uint64_t m = h_base_masks[id];
    for (uint32_t t = 0; t < kNumTags; ++t) {
      if ((m >> t) & 1ULL) {
        h_tag_bitsets[static_cast<size_t>(t) * kWordsPerTag + (id >> 5u)] |= (1u << (id & 31u));
      }
    }
  }
  h_global_tags_u32.assign(global_tag_rows, 0u);
  for (uint32_t q = 0; q < global_tag_rows; ++q) {
    h_global_tags_u32[q] = static_cast<uint32_t>(__builtin_ctzll(h_query_masks[q]));
  }
}

template <template <typename> class DeviceT, template <typename> class PinnedT>
inline void derive_and_upload_shared_request_inputs(
    bool derive_sigs,
    uint32_t global_tag_rows,
    const SearchOptions& o,
    bool use_guidance_kernel,
    const std::array<uint32_t, kNumTags>& tag_to_sig_mask,
    PinnedT<float>& hp_queries,
    PinnedT<uint32_t>& hp_query_tags,
    PinnedT<uint32_t>& hp_query_sig_masks,
    PinnedT<uint64_t>& hp_query_masks,
    PinnedT<int32_t>& hp_slice_tags_i32,
    DeviceT<float>& d_queries,
    DeviceT<uint32_t>& d_query_tags,
    DeviceT<uint32_t>& d_query_sig_masks,
    DeviceT<uint64_t>& d_query_masks,
    DeviceT<int32_t>& d_slice_tags_i32,
    cudaStream_t stream,
    bool use_generic_filter = false,
    bool use_generic_guidance = false,
    const navix_generic::QueryPredicateDesc* hp_query_preds_ptr = nullptr,
    navix_generic::QueryPredicateDesc* d_query_preds_ptr = nullptr) {
  CUDA(cudaMemcpyAsync(d_queries.ptr, hp_queries.ptr, d_queries.count * sizeof(float), cudaMemcpyHostToDevice, stream));
  if (use_generic_filter) {
    if (hp_query_preds_ptr != nullptr && d_query_preds_ptr != nullptr) {
      CUDA(cudaMemcpyAsync(
          d_query_preds_ptr, hp_query_preds_ptr,
          static_cast<size_t>(global_tag_rows) * sizeof(navix_generic::QueryPredicateDesc),
          cudaMemcpyHostToDevice, stream));
    }
    if (use_guidance_kernel && !use_generic_guidance) {
      if (derive_sigs) {
        for (uint32_t q = 0; q < o.queries; ++q) {
          hp_slice_tags_i32.ptr[q] = static_cast<int32_t>(hp_query_tags.ptr[o.query_id_offset + q]);
        }
      }
      CUDA(cudaMemcpyAsync(d_slice_tags_i32.ptr, hp_slice_tags_i32.ptr, size_t(o.queries) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }
    return;
  }
  if (derive_sigs) {
    for (uint32_t q = 0; q < global_tag_rows; ++q) {
      const uint32_t t = hp_query_tags.ptr[q];
      hp_query_sig_masks.ptr[q] = tag_to_sig_mask[t];
      hp_query_masks.ptr[q] = (1ULL << t);
    }
    if (use_guidance_kernel) {
      for (uint32_t q = 0; q < o.queries; ++q) {
        hp_slice_tags_i32.ptr[q] = static_cast<int32_t>(hp_query_tags.ptr[o.query_id_offset + q]);
      }
    }
  }
  CUDA(cudaMemcpyAsync(d_query_tags.ptr, hp_query_tags.ptr, d_query_tags.count * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
  CUDA(cudaMemcpyAsync(d_query_sig_masks.ptr, hp_query_sig_masks.ptr, d_query_sig_masks.count * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
  CUDA(cudaMemcpyAsync(d_query_masks.ptr, hp_query_masks.ptr, d_query_masks.count * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
  if (use_guidance_kernel) {
    CUDA(cudaMemcpyAsync(d_slice_tags_i32.ptr, hp_slice_tags_i32.ptr, size_t(o.queries) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
  }
}

namespace detail {

template <typename HooksT, typename = void>
struct has_9arg_launch_guidance : std::false_type {};

template <typename HooksT>
struct has_9arg_launch_guidance<
    HooksT,
    std::void_t<decltype(HooksT::launch_guidance(
        std::declval<const float*>(), std::declval<const int32_t*>(), uint32_t{},
        std::declval<const float*>(), std::declval<const uint32_t*>(),
        std::declval<uint16_t*>(), std::declval<uint32_t*>(),
        std::declval<cudaStream_t>(), uint32_t{}))>> : std::true_type {};

template <typename HooksT, typename = void>
struct has_entry_32_128_fn : std::false_type {};

template <typename HooksT>
struct has_entry_32_128_fn<
    HooksT,
    std::void_t<decltype(HooksT::entry_32_128_fn())>> : std::true_type {};

template <typename HooksT, typename = void>
struct has_compute_centroid_svd_ranks_host : std::false_type {};

template <typename HooksT>
struct has_compute_centroid_svd_ranks_host<
    HooksT,
    std::void_t<decltype(HooksT::compute_centroid_svd_ranks_host(
        std::declval<const float*>(), uint32_t{}, uint32_t{},
        std::declval<std::vector<uint16_t>&>()))>> : std::true_type {};

template <typename HooksT, typename = void>
struct has_prepare_online_query_schedule : std::false_type {};

template <typename HooksT>
struct has_prepare_online_query_schedule<
    HooksT,
    std::void_t<decltype(HooksT::prepare_online_query_schedule(
        uint32_t{}, std::declval<uint32_t*>(), std::declval<cudaStream_t>()))>> : std::true_type {};

template <typename HooksT, typename = void>
struct has_launch_online_query_schedule : std::false_type {};

template <typename HooksT>
struct has_launch_online_query_schedule<
    HooksT,
    std::void_t<decltype(HooksT::launch_online_query_schedule(
        std::declval<const int32_t*>(), std::declval<const uint16_t*>(), uint32_t{},
        std::declval<const uint16_t*>(), std::declval<uint32_t*>(),
        std::declval<cudaStream_t>()))>> : std::true_type {};

template <typename HooksT, typename = void>
struct has_launch_generic_guidance : std::false_type {};

template <typename HooksT>
struct has_launch_generic_guidance<
    HooksT,
    std::void_t<decltype(HooksT::launch_generic_guidance(
        std::declval<const float*>(), uint32_t{}, uint32_t{},
        std::declval<const float*>(), std::declval<const uint32_t*>(),
        std::declval<const navix_generic::GenericFilterData&>(),
        std::declval<uint16_t*>(), std::declval<uint32_t*>(),
        std::declval<cudaStream_t>()))>> : std::true_type {};

}  // namespace detail

template <
    typename HooksT,
    template <typename> class DeviceT,
    template <typename> class PinnedT,
    typename StreamT,
    typename EventT,
    typename DescriptorT,
    typename FilterCtxT>
inline void execute_shared_request_pass(
    std::atomic<bool>& scratch_in_flight,
    bool record_timing,
    uint32_t rep_idx,
    RepTiming& out_t,
    bool use_guidance_kernel,
    uint32_t global_tag_rows,
    const SearchOptions& o,
    const std::array<uint32_t, kNumTags>& tag_to_sig_mask,
    uint32_t n_base,
    uint32_t min_valid,
    size_t shared_bytes,
    const uint32_t* active_seed_ptr,
    uint32_t actual_num_seeds,
    StreamT& stream,
    EventT& ev_start,
    EventT& ev_stop,
    RunProgressLedger& progress,
    DeviceT<float>& d_queries,
    DeviceT<uint32_t>& d_query_tags,
    DeviceT<uint32_t>& d_query_sig_masks,
    DeviceT<uint64_t>& d_query_masks,
    DeviceT<int32_t>& d_slice_tags_i32,
    DeviceT<float>& d_centroids,
    DeviceT<uint32_t>& d_entry_ids,
    DeviceT<uint16_t>& d_routes,
    DeviceT<uint32_t>& d_seeds,
    DeviceT<uint32_t>& d_next_query,
    DeviceT<uint32_t>& d_ids,
    DeviceT<float>& d_dists,
    DeviceT<uint32_t>& d_graph,
    DeviceT<uint32_t>& d_visited,
    DeviceT<uint32_t>& d_iters,
    DeviceT<DescriptorT>& d_desc,
    DeviceT<FilterCtxT>& d_ctx,
    PinnedT<float>& hp_queries,
    PinnedT<uint32_t>& hp_query_tags,
    PinnedT<uint32_t>& hp_query_sig_masks,
    PinnedT<uint64_t>& hp_query_masks,
    PinnedT<int32_t>& hp_slice_tags_i32,
    PinnedT<uint32_t>& hp_ids,
    PinnedT<float>& hp_dists,
    uint32_t leaves_per_cluster = 1u,
    bool use_online_schedule = false,
    const uint16_t* d_cluster_rank_ptr = nullptr,
    uint32_t* d_sorted_qids_ptr = nullptr,
    bool use_generic_filter = false,
    bool use_generic_guidance = false,
    const uint32_t* d_cluster_offsets_ptr = nullptr,
    const navix_generic::GenericFilterData* generic_filter_data = nullptr,
    const navix_generic::QueryPredicateDesc* hp_query_preds_ptr = nullptr,
    navix_generic::QueryPredicateDesc* d_query_preds_ptr = nullptr) {
  SerialRequestGuard guard(scratch_in_flight);
  auto launch_resident_pipeline = [&]() {
    if (use_guidance_kernel) {
      if (use_generic_guidance) {
        if constexpr (detail::has_launch_generic_guidance<HooksT>::value) {
          CUDA(HooksT::launch_generic_guidance(
              d_queries.ptr, o.queries, o.query_id_offset,
              d_centroids.ptr, d_cluster_offsets_ptr, *generic_filter_data,
              d_routes.ptr, d_seeds.ptr, stream.value));
        } else {
          throw std::runtime_error("--cluster-offsets generic guidance is not supported by this binary arm");
        }
      } else if constexpr (detail::has_9arg_launch_guidance<HooksT>::value) {
        CUDA(HooksT::launch_guidance(
            d_queries.ptr, d_slice_tags_i32.ptr, o.queries,
            d_centroids.ptr, d_entry_ids.ptr, d_routes.ptr, d_seeds.ptr,
            stream.value, leaves_per_cluster));
      } else {
        if (leaves_per_cluster != 1u) {
          throw std::runtime_error("HooksT::launch_guidance does not support leaves_per_cluster > 1");
        }
        CUDA(HooksT::launch_guidance(
            d_queries.ptr, d_slice_tags_i32.ptr, o.queries,
            d_centroids.ptr, d_entry_ids.ptr, d_routes.ptr, d_seeds.ptr, stream.value));
      }
      progress.kernels_launched += 1ULL;
      if (use_online_schedule) {
        if constexpr (detail::has_launch_online_query_schedule<HooksT>::value) {
          CUDA(HooksT::launch_online_query_schedule(
              d_slice_tags_i32.ptr, d_routes.ptr, o.queries,
              d_cluster_rank_ptr, d_sorted_qids_ptr, stream.value));
          progress.kernels_launched += 2ULL;
        } else {
          throw std::runtime_error("--online-query-schedule 1 is not supported by this binary arm");
        }
      }
    }
    CUDA(cudaMemsetAsync(d_next_query.ptr, 0, sizeof(uint32_t), stream.value));
    HooksT::launch_search(
        d_ids.ptr, d_dists.ptr, d_queries.ptr, d_graph.ptr, d_visited.ptr, d_iters.ptr,
        o.itopk, o.cap, o.search_width, o.budget, min_valid, o.query_id_offset,
        d_desc.ptr, n_base, d_ctx.ptr, active_seed_ptr, actual_num_seeds,
        o.persistent_workers, o.batch_size, shared_bytes, stream.value, o.hash_bitlen);
    CUDA(cudaGetLastError());
    progress.kernels_launched += 1ULL;
  };

  if (o.timing_mode == "original-search") {
    if (record_timing) CUDA(cudaEventRecord(ev_start.value, stream.value));
    launch_resident_pipeline();
    if (record_timing) {
      CUDA(cudaEventRecord(ev_stop.value, stream.value));
      CUDA(cudaEventSynchronize(ev_stop.value));
      float ms = 0.0f;
      CUDA(cudaEventElapsedTime(&ms, ev_start.value, ev_stop.value));
      out_t.rep = rep_idx;
      out_t.has_orig = true;
      out_t.orig_search_ms = static_cast<double>(ms);
    } else {
      CUDA(cudaStreamSynchronize(stream.value));
    }
  } else {
    const auto t_req_start = std::chrono::steady_clock::now();
    derive_and_upload_shared_request_inputs<DeviceT, PinnedT>(
        true, global_tag_rows, o, use_guidance_kernel, tag_to_sig_mask,
        hp_queries, hp_query_tags, hp_query_sig_masks, hp_query_masks, hp_slice_tags_i32,
        d_queries, d_query_tags, d_query_sig_masks, d_query_masks, d_slice_tags_i32, stream.value,
        use_generic_filter, use_generic_guidance, hp_query_preds_ptr, d_query_preds_ptr);
    if (record_timing) CUDA(cudaEventRecord(ev_start.value, stream.value));
    launch_resident_pipeline();
    if (record_timing) CUDA(cudaEventRecord(ev_stop.value, stream.value));
    CUDA(cudaMemcpyAsync(hp_ids.ptr, d_ids.ptr, d_ids.count * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream.value));
    CUDA(cudaMemcpyAsync(hp_dists.ptr, d_dists.ptr, d_dists.count * sizeof(float), cudaMemcpyDeviceToHost, stream.value));
    CUDA(cudaStreamSynchronize(stream.value));
    const auto t_req_stop = std::chrono::steady_clock::now();
    if (record_timing) {
      float res_ms = 0.0f;
      CUDA(cudaEventElapsedTime(&res_ms, ev_start.value, ev_stop.value));
      out_t.rep = rep_idx;
      out_t.has_complete = true;
      out_t.caller_ms = std::chrono::duration<double, std::milli>(t_req_stop - t_req_start).count();
      out_t.resident_ms = static_cast<double>(res_ms);
    }
  }
}

inline void write_runtime_inspection_file(
    const SearchOptions& o,
    const ArmCompileConfig& arm,
    uint32_t num_seeds,
    const FileDigest& exe_digest,
    const BoundBuildProvenance& build_provenance,
    const GpuDeviceInfo& gpu,
    const RuntimeOccupancyInfo& occ,
    const std::vector<LoadedLibraryInfo>& loaded_libs) {
  std::ostringstream insp;
  insp << "{\n"
       << "  \"schema_version\": \"g0_guided_seeds_runtime_inspect_v1\",\n"
       << "  \"status\": \"INSPECTED\",\n"
       << "  \"benchmark_executed\": false,\n"
       << "  \"kernels_launched\": 0,\n"
       << "  \"binary_arm\": \"" << json_escape(arm.binary_arm) << "\",\n"
       << "  \"endpoint_label\": \"" << json_escape(arm_effective_endpoint_label(arm)) << "\",\n"
       << "  \"shared_correction_id\": "
       << (arm_has_shared_correction(arm) ? ("\"" + json_escape(arm.shared_correction_id) + "\"") : "null") << ",\n"
       << "  \"original_a_equivalent\": " << (arm_effective_original_a_equivalent(arm) ? "true" : "false") << ",\n"
       << "  \"protocol_amendment_id\": "
       << ((arm_has_shared_correction(arm) && arm.protocol_amendment_id != nullptr && arm.protocol_amendment_id[0] != '\0')
               ? ("\"" + json_escape(arm.protocol_amendment_id) + "\"")
               : "null") << ",\n"
       << "  \"protocol_amendment_sha256\": "
       << ((arm_has_shared_correction(arm) && arm.protocol_amendment_sha256 != nullptr && arm.protocol_amendment_sha256[0] != '\0')
               ? ("\"" + json_escape(arm.protocol_amendment_sha256) + "\"")
               : "null") << ",\n"
       << "  \"seed_mode\": \"" << json_escape(o.seed_mode) << "\",\n"
       << "  \"pid\": " << static_cast<long long>(getpid()) << ",\n"
       << "  \"executable\": ";
  write_executable_digest_json(insp, exe_digest);
  insp << ",\n  \"build_provenance\": ";
  write_build_provenance_json(insp, build_provenance);
  insp << ",\n"
       << "  \"gpu\": {\n"
       << "    \"ordinal\": " << gpu.ordinal << ",\n"
       << "    \"name\": \"" << json_escape(gpu.name) << "\",\n"
       << "    \"uuid\": \"" << json_escape(gpu.uuid) << "\",\n"
       << "    \"sm_count\": " << gpu.sm_count << ",\n"
       << "    \"runtime_occupancy_entry_64_128\": {\n"
       << "      \"active_ctas_per_sm\": " << occ.active_ctas_per_sm << ",\n"
       << "      \"num_regs\": " << occ.num_regs << ",\n"
       << "      \"static_shared_bytes\": " << occ.static_shared_bytes << ",\n"
       << "      \"local_bytes\": " << occ.local_bytes << ",\n"
       << "      \"dynamic_shared_bytes\": " << occ.dynamic_shared_bytes << "\n"
       << "    }\n"
       << "  },\n"
       << "  \"effective_config\": " << build_effective_config_json(o, arm, num_seeds) << ",\n"
       << "  \"loaded_libraries\": ";
  write_loaded_libs_json(insp, loaded_libs);
  insp << "\n}\n";
  write_text_checked(o.output / "runtime_inspection.json", insp.str());
  std::cout << "RUNTIME_INSPECTION_OK arm=" << arm.binary_arm
            << " active_ctas_per_sm=" << occ.active_ctas_per_sm
            << " libs=" << loaded_libs.size() << "\n";
}

template <
    template <typename> class DeviceT,
    template <typename> class PinnedT,
    typename StreamT,
    typename EventT,
    typename DescriptorT,
    typename FilterCtxT,
    typename HooksT>
inline int run_search_driver_impl(int argc, char** argv) {
  const auto arm = HooksT::compile_config();
  const std::string start_utc = utc_now_iso();
  SearchOptions o;
  bool output_created = false;
  FileDigest exe_digest{};
  BoundBuildProvenance build_provenance{};
  GpuDeviceInfo gpu{};
  RuntimeOccupancyInfo occ{};
  std::vector<LoadedLibraryInfo> loaded_libs;
  RunProgressLedger progress{};

  auto write_run_manifest = [&](
      const std::string& completion_status,
      int return_code,
      const std::string& error_msg,
      const std::vector<FileDigest>& output_digests) {
    if (!output_created) return;
    write_run_manifest_file(
        o.output, argc, argv, start_utc, o, arm, exe_digest, build_provenance,
        gpu, occ, loaded_libs, progress, completion_status, return_code, error_msg, output_digests);
  };

  try {
    o = parse_search_options(argc, argv, arm);
    progress.actual_num_seeds = (o.seed_mode == "guided") ? kGuidedSeedStride : 0u;
    exe_digest = capture_running_executable_digest();
    if (!o.inspect_runtime_only) {
      build_provenance = verify_completed_build_provenance(
          o.build_manifest, o.expected_build_manifest_sha256, o.protocol_sha256, arm.binary_arm, exe_digest);
      verify_arm_provenance_alignment(arm, build_provenance);
    }
    gpu = select_expected_gpu3();
    const size_t base_shared_bytes = HooksT::dynamic_shared_bytes();
    const size_t extra_width_bytes = (o.search_width > 4u)
        ? (static_cast<size_t>(o.search_width - 4u) * 32u * (sizeof(uint32_t) * 2u + sizeof(float)) +
           static_cast<size_t>(o.search_width - 4u) * sizeof(uint32_t) * 3u + 64u)
        : 0u;
    const size_t shared_bytes = base_shared_bytes + extra_width_bytes;
    const void* active_entry_fn = HooksT::entry_64_128_fn();
    CUDA(cudaFuncSetAttribute(
        HooksT::entry_64_128_fn(),
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(shared_bytes)));
    if constexpr (detail::has_entry_32_128_fn<HooksT>::value) {
      CUDA(cudaFuncSetAttribute(
          HooksT::entry_32_128_fn(),
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(shared_bytes)));
      if (o.itopk <= 32u) {
        active_entry_fn = HooksT::entry_32_128_fn();
      }
    }
    occ = query_kernel_runtime_occupancy(active_entry_fn, shared_bytes);
    loaded_libs = capture_loaded_libraries();

    claim_exclusive_output_directory(o.output);
    output_created = true;

    const uint32_t empty_num_seeds = progress.actual_num_seeds;
    if (o.inspect_runtime_only) {
      write_runtime_inspection_file(
          o, arm, empty_num_seeds, exe_digest, build_provenance, gpu, occ, loaded_libs);
      return 0;
    }

    write_run_manifest("RUNNING", -1, "", {});

    if (o.queries == 0u) {
      progress.load_host_ms = 0.0;
      progress.has_load_host_ms = true;
      progress.setup_index_ms = 0.0;
      progress.has_setup_index_ms = true;
      progress.extra_guidance_index_bytes = 0ULL;
      progress.has_extra_guidance_index_bytes = true;
      const std::vector<std::string> empty_bins = {
          "repetitions_ids.u32", "repetitions_dists.f32", "repetitions_iters.u32",
          "final_ids.u32", "final_dists.f32", "iters.u32",
      };
      std::vector<FileDigest> digests;
      for (const auto& fn : empty_bins) {
        write_raw_checked<uint32_t>(o.output / fn, nullptr, 0);
        digests.push_back(hash_file(o.output / fn));
      }
      if (arm.compiled_trace_enabled) {
        write_raw_checked<uint32_t>(o.output / "trace_entries.bin", nullptr, 0);
        write_raw_checked<uint32_t>(o.output / "trace_query_summaries.bin", nullptr, 0);
        write_raw_checked<uint32_t>(o.output / "trace_iter_frontier.bin", nullptr, 0);
        digests.push_back(hash_file(o.output / "trace_entries.bin"));
        digests.push_back(hash_file(o.output / "trace_query_summaries.bin"));
        digests.push_back(hash_file(o.output / "trace_iter_frontier.bin"));
      }
      std::ostringstream ts;
      ts << "{\n"
         << "  \"schema_version\": \"g0_guided_seeds_timings_v1\",\n"
         << "  \"run_name\": \"" << json_escape(o.run_name) << "\",\n"
         << "  \"arm_id\": \"" << json_escape(o.arm_id) << "\",\n"
         << "  \"block_id\": " << o.block_id << ",\n"
         << "  \"protocol_sha256\": \"" << json_escape(o.protocol_sha256) << "\",\n"
         << "  \"seed_mode\": \"" << json_escape(o.seed_mode) << "\",\n"
         << "  \"timing_mode\": \"" << json_escape(o.timing_mode) << "\",\n"
         << "  \"queries\": 0,\n"
         << "  \"warmup\": " << o.warmup << ",\n"
         << "  \"repetitions\": " << o.repetitions << ",\n"
         << "  \"cap\": " << o.cap << ",\n"
         << "  \"median_convention\": \"ordinary_even_length_average_of_middle_pair\",\n"
         << "  \"median_caller_batch_ms\": null,\n"
         << "  \"caller_batch_qps\": null,\n"
         << "  \"median_resident_pipeline_ms\": null,\n"
         << "  \"resident_pipeline_qps\": null,\n"
         << "  \"median_original_search_ms\": null,\n"
         << "  \"original_search_qps\": null,\n"
         << "  \"repetitions_records\": []\n"
         << "}\n";
      write_text_checked(o.output / "timings.json", ts.str());
      digests.push_back(hash_file(o.output / "timings.json"));
      write_run_manifest("COMPLETED", 0, "", digests);
      return 0;
    }

    // 1. Load Host Data (outside timing)
    const auto t_load_0 = std::chrono::steady_clock::now();
    std::vector<float> h_base_vecs;
    uint32_t n_base = 0, base_dim = 0;
    read_fbin_strict(o.dataset / "base.fbin", h_base_vecs, n_base, base_dim, kDim, false);
    if (!o.allow_noncanonical_shapes && n_base != 1000000u) {
      throw std::runtime_error("Canonical SIFT1M requires 1000000 base vectors");
    }

    std::vector<float> h_query_vecs;
    uint32_t n_q = 0, q_dim = 0;
    read_fbin_strict(o.dataset / "query.fbin", h_query_vecs, n_q, q_dim, kDim, true, o.queries, o.query_id_offset);

    const uint32_t global_tag_rows = o.query_id_offset + o.queries;
    const bool use_generic_filter = (o.filter_mode == "generic");
    const uint32_t cat_mode_u32 = (o.cat_mode == "or") ? 1u : 0u;

    std::vector<uint64_t> h_base_masks;
    std::vector<uint64_t> h_query_masks;
    GenericSpmatCSR base_csr;
    GenericSpmatCSR query_csr;
    std::vector<float> h_base_num_attrs;
    uint32_t num_num_cols = 0u;
    std::vector<QueryRangeRecord> h_query_ranges;
    uint32_t range_clauses_per_query = 0u;

    if (use_generic_filter) {
      read_spmat_generic_csr(o.dataset / "base.spmat", base_csr, n_base, n_base);
      if (o.query_dnf.empty()) {
        read_spmat_generic_csr(o.dataset / "query.spmat", query_csr, global_tag_rows, global_tag_rows);
      }
      if (!o.base_num_attrs.empty()) {
        read_base_num_attrs_strict(o.base_num_attrs, n_base, num_num_cols, h_base_num_attrs);
        if (!o.query_ranges.empty()) {
          read_query_ranges_strict(o.query_ranges, global_tag_rows, num_num_cols, range_clauses_per_query, h_query_ranges);
        }
      }
      // Keep 1-element dummy legacy arrays unless legacy entry-ids validation needs 64-bit masks
      h_base_masks.assign(1u, 0ULL);
      h_query_masks.assign(global_tag_rows, 0ULL);
    } else {
      read_spmat_strict(o.dataset / "base.spmat", h_base_masks, n_base, n_base, false);
      read_spmat_strict(o.dataset / "query.spmat", h_query_masks, global_tag_rows, global_tag_rows, true);
    }

    std::vector<uint32_t> h_graph;
    uint32_t graph_rows = 0, graph_deg = 0;
    load_cagra_index_v6_strict(o.index, h_graph, graph_rows, graph_deg, n_base, o.allow_noncanonical_shapes);

    std::vector<uint64_t> h_twohop_offsets;
    std::vector<uint32_t> h_twohop_candidate_ids;
    std::vector<uint64_t> h_twohop_group_offsets;
    std::vector<uint64_t> h_twohop_group_tag_summaries;
    uint64_t twohop_cache_bytes = 0ULL;
    if (!o.twohop_feature_cache.empty()) {
#if !NAVIX_TWOHOP_FEATURE_CACHE
      throw std::runtime_error("Two-hop feature cache requires the search_b_twohop target");
#endif
      const auto cache_dir = o.twohop_feature_cache;
      if (!fs::is_directory(cache_dir)) {
        throw std::runtime_error("--twohop-feature-cache must name a directory");
      }
      const auto offsets_path = cache_dir / "twohop_offsets.u64";
      const auto ids_path = cache_dir /
          (o.twohop_feature_order == "path" ? "twohop_path_ids.u32" : "twohop_feature_ids.u32");
      const auto group_offsets_path = cache_dir / "group_offsets_16.u64";
      const auto summaries_path = cache_dir /
          (o.twohop_feature_order == "path" ? "path_group_summaries_16.u64"
                                              : "feature_group_summaries_16.u64");
      const auto cache_manifest = parse_json_file_strict(cache_dir / "cache_manifest.json");
      for (const auto& input : std::array<std::pair<fs::path, const char*>, 2>{
               std::make_pair(o.index, "graph_index_sha256"),
               std::make_pair(o.dataset / "base.spmat", "base_spmat_sha256")}) {
        if (hash_file(input.first).sha256 !=
            cache_manifest.req(input.second, "two-hop cache").as_str(input.second)) {
          throw std::runtime_error("Two-hop cache was built for different graph IDs or attributes");
        }
      }
      for (const auto& path : {offsets_path, ids_path, group_offsets_path, summaries_path}) {
        const std::string name = path.filename().string();
        const auto& expected = cache_manifest.req("files", "two-hop cache").req(name, name.c_str());
        const auto actual = hash_file(path);
        if (actual.size_bytes != expected.req("size_bytes", name.c_str()).as_u64(name.c_str()) ||
            actual.sha256 != expected.req("sha256", name.c_str()).as_str(name.c_str())) {
          throw std::runtime_error("Two-hop cache checksum mismatch: " + name);
        }
      }
      load_exact_raw_file(offsets_path, static_cast<size_t>(n_base) + 1u,
                          h_twohop_offsets, "two-hop candidate offsets");
      if (h_twohop_offsets.front() != 0u ||
          !std::is_sorted(h_twohop_offsets.begin(), h_twohop_offsets.end())) {
        throw std::runtime_error("Two-hop candidate offsets must be monotonic and start at zero");
      }
      const uint64_t id_bytes = fs::file_size(ids_path);
      if ((id_bytes % sizeof(uint32_t)) != 0u ||
          id_bytes / sizeof(uint32_t) != h_twohop_offsets.back()) {
        throw std::runtime_error("Two-hop candidate ID file size does not match its offsets");
      }
      load_exact_raw_file(ids_path, static_cast<size_t>(h_twohop_offsets.back()),
                          h_twohop_candidate_ids, "two-hop candidate IDs");
      load_exact_raw_file(group_offsets_path, static_cast<size_t>(n_base) + 1u,
                          h_twohop_group_offsets, "two-hop group offsets");
      if (h_twohop_group_offsets.front() != 0u ||
          !std::is_sorted(h_twohop_group_offsets.begin(), h_twohop_group_offsets.end())) {
        throw std::runtime_error("Two-hop group offsets must be monotonic and start at zero");
      }
      const uint64_t summary_bytes = fs::file_size(summaries_path);
      if ((summary_bytes % sizeof(uint64_t)) != 0u ||
          summary_bytes / sizeof(uint64_t) != h_twohop_group_offsets.back()) {
        throw std::runtime_error("Two-hop tile summary file size does not match its offsets");
      }
      load_exact_raw_file(summaries_path, static_cast<size_t>(h_twohop_group_offsets.back()),
                          h_twohop_group_tag_summaries, "two-hop group tag summaries");
      for (uint32_t row = 0u; row < n_base; ++row) {
        const uint64_t candidate_count = h_twohop_offsets[row + 1u] - h_twohop_offsets[row];
        const uint64_t group_count = h_twohop_group_offsets[row + 1u] - h_twohop_group_offsets[row];
        if (group_count != (candidate_count + 15u) / 16u) {
          throw std::runtime_error("Two-hop group count must match 16-ID candidate tiles");
        }
      }
      if (std::find_if(h_twohop_candidate_ids.begin(), h_twohop_candidate_ids.end(),
                       [n_base](uint32_t id) { return id >= n_base; }) !=
          h_twohop_candidate_ids.end()) {
        throw std::runtime_error("Two-hop candidate ID is outside the graph index");
      }
      twohop_cache_bytes =
          static_cast<uint64_t>(h_twohop_offsets.size() + h_twohop_group_offsets.size()) * sizeof(uint64_t) +
          static_cast<uint64_t>(h_twohop_candidate_ids.size()) * sizeof(uint32_t) +
          static_cast<uint64_t>(h_twohop_group_tag_summaries.size()) * sizeof(uint64_t);
    }

    std::vector<uint32_t> h_region_offsets;
    std::vector<uint32_t> h_region_members;
    std::vector<uint32_t> h_node_regions;
    std::vector<uint32_t> h_region_tile_offsets;
    std::vector<uint32_t> h_region_tile_row_offsets;
    std::vector<uint64_t> h_region_tile_tag_summaries;
    uint32_t region_count = 0u;
    if (o.region_layout != "none") {
      const uint64_t offsets_bytes = fs::file_size(o.region_offsets);
      const uint64_t members_bytes = fs::file_size(o.region_members);
      if ((offsets_bytes % sizeof(uint32_t)) != 0u || members_bytes != static_cast<uint64_t>(n_base) * sizeof(uint32_t)) {
        throw std::runtime_error("Region files have invalid raw uint32 sizes");
      }
      load_exact_raw_file(o.region_offsets, offsets_bytes / sizeof(uint32_t), h_region_offsets, "--region-offsets");
      load_exact_raw_file(o.region_members, n_base, h_region_members, "--region-members");
      if (!o.region_tile_row_offsets.empty()) {
        const uint64_t tile_row_bytes = fs::file_size(o.region_tile_row_offsets);
        if (tile_row_bytes % sizeof(uint32_t) != 0u) {
          throw std::runtime_error("--region-tile-row-offsets must contain raw uint32 values");
        }
        load_exact_raw_file(o.region_tile_row_offsets, tile_row_bytes / sizeof(uint32_t),
                            h_region_tile_row_offsets, "--region-tile-row-offsets");
      }
      if (h_region_offsets.size() < 2u || h_region_offsets.front() != 0u || h_region_offsets.back() != n_base) {
        throw std::runtime_error("Region offsets must begin at zero and cover every base vector");
      }
      region_count = static_cast<uint32_t>(h_region_offsets.size() - 1u);
      if (region_count > 8192u) {
        throw std::runtime_error("Region count exceeds the GPU local-lookup limit of 8192");
      }
      h_node_regions.assign(n_base, std::numeric_limits<uint32_t>::max());
      for (uint32_t r = 0u; r < region_count; ++r) {
        const uint32_t begin = h_region_offsets[r];
        const uint32_t end = h_region_offsets[r + 1u];
        if (begin >= end || end > n_base) {
          throw std::runtime_error("Every region must be nonempty and have valid offsets");
        }
        for (uint32_t pos = begin; pos < end; ++pos) {
          const uint32_t id = h_region_members[pos];
          if (id >= n_base || h_node_regions[id] != std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("Region membership must be a disjoint partition of vector IDs");
          }
          h_node_regions[id] = r;
        }
      }
      if (std::find(h_node_regions.begin(), h_node_regions.end(), std::numeric_limits<uint32_t>::max()) != h_node_regions.end()) {
        throw std::runtime_error("Region membership omitted one or more base vectors");
      }
      if (h_region_tile_row_offsets.empty()) {
        h_region_tile_row_offsets.push_back(0u);
        for (uint32_t r = 0u; r < region_count; ++r) {
          const uint32_t begin = h_region_offsets[r];
          const uint32_t end = h_region_offsets[r + 1u];
          for (uint32_t row = begin; row < end; row += 32u) {
            h_region_tile_row_offsets.push_back(std::min(row + 32u, end));
          }
        }
      }
      if (h_region_tile_row_offsets.size() < 2u || h_region_tile_row_offsets.front() != 0u ||
          h_region_tile_row_offsets.back() != n_base) {
        throw std::runtime_error("Region tile-row offsets must begin at zero and cover every member row");
      }
      for (size_t tile = 0u; tile + 1u < h_region_tile_row_offsets.size(); ++tile) {
        const uint32_t begin = h_region_tile_row_offsets[tile];
        const uint32_t end = h_region_tile_row_offsets[tile + 1u];
        if (begin >= end || end - begin > 32u) {
          throw std::runtime_error("Every local-search tile must contain between 1 and 32 rows");
        }
      }
      h_region_tile_offsets.assign(static_cast<size_t>(region_count) + 1u, 0u);
      for (uint32_t r = 0u; r < region_count; ++r) {
        const uint32_t row_begin = h_region_offsets[r];
        const uint32_t row_end = h_region_offsets[r + 1u];
        const auto tile_begin = std::lower_bound(h_region_tile_row_offsets.begin(),
                                                 h_region_tile_row_offsets.end(), row_begin);
        const auto tile_end = std::lower_bound(h_region_tile_row_offsets.begin(),
                                               h_region_tile_row_offsets.end(), row_end);
        if (tile_begin == h_region_tile_row_offsets.end() || *tile_begin != row_begin ||
            tile_end == h_region_tile_row_offsets.end() || *tile_end != row_end) {
          throw std::runtime_error("A tile boundary must exist at every region boundary");
        }
        h_region_tile_offsets[r] = static_cast<uint32_t>(tile_begin - h_region_tile_row_offsets.begin());
        h_region_tile_offsets[r + 1u] = static_cast<uint32_t>(tile_end - h_region_tile_row_offsets.begin());
      }
    }

    std::vector<float> h_centroids;
    std::vector<uint32_t> h_entry_ids;
    std::vector<uint32_t> h_cluster_offsets;
    std::vector<uint32_t> h_manual_seeds;
    uint32_t actual_num_seeds = (o.seed_mode == "guided") ? kGuidedSeedStride : 0u;
    uint32_t leaves_per_cluster = 1u;
    uint64_t extra_guidance_index_bytes = 0ULL;

    if (o.seed_mode == "none") {
      actual_num_seeds = 0u;
      extra_guidance_index_bytes = 0ULL;
    } else if (!o.seeds_file.empty()) {
      actual_num_seeds = kGuidedSeedStride;
      load_exact_raw_file(o.seeds_file, static_cast<size_t>(o.queries) * actual_num_seeds, h_manual_seeds, "--seeds-file");
      extra_guidance_index_bytes = static_cast<uint64_t>(h_manual_seeds.size()) * sizeof(uint32_t);
    } else {
      actual_num_seeds = kGuidedSeedStride;
      load_exact_raw_file(o.centroids, static_cast<size_t>(kNumClusters) * kDim, h_centroids, "--centroids");
      for (float v : h_centroids) {
        if (!std::isfinite(v)) throw std::runtime_error("Non-finite float in --centroids");
      }
      if (!o.cluster_offsets.empty()) {
        load_exact_raw_file(o.cluster_offsets, static_cast<size_t>(kNumClusters) + 1u, h_cluster_offsets, "--cluster-offsets");
        if (h_cluster_offsets[0] != 0u || h_cluster_offsets[kNumClusters] != n_base) {
          throw std::runtime_error("Invalid --cluster-offsets endpoints (expected [0, n_base])");
        }
        for (uint32_t c = 0u; c < kNumClusters; ++c) {
          if (h_cluster_offsets[c] > h_cluster_offsets[c + 1u]) {
            throw std::runtime_error("Non-monotonic --cluster-offsets");
          }
        }
        extra_guidance_index_bytes = static_cast<uint64_t>(h_centroids.size()) * sizeof(float) +
                                     static_cast<uint64_t>(h_cluster_offsets.size()) * sizeof(uint32_t);
      } else {
        assert_no_journal_path(o.entry_ids, "--entry-ids");
        const size_t base_count = static_cast<size_t>(kNumClusters) * kNumTags;
        const size_t base_bytes = base_count * sizeof(uint32_t);
        const uint64_t file_bytes = fs::file_size(o.entry_ids);
        if (file_bytes < base_bytes || (file_bytes % base_bytes) != 0ULL) {
          throw std::runtime_error("Unexpected byte size for --entry-ids: " + o.entry_ids.string());
        }
        const uint64_t ratio = file_bytes / base_bytes;
        if (ratio != 1ULL && ratio != 2ULL && ratio != 4ULL && ratio != 8ULL && ratio != 16ULL && ratio != 32ULL) {
          throw std::runtime_error(
              "Unsupported leaves_per_cluster (" + std::to_string(ratio) +
              ") for --entry-ids; expected one of {1, 2, 4, 8, 16, 32}");
        }
        leaves_per_cluster = static_cast<uint32_t>(ratio);
        load_exact_raw_file(o.entry_ids, base_count * leaves_per_cluster, h_entry_ids, "--entry-ids");
        for (uint32_t c = 0; c < kNumClusters; ++c) {
          for (uint32_t t = 0; t < kNumTags; ++t) {
            for (uint32_t l = 0; l < leaves_per_cluster; ++l) {
              const uint32_t id = h_entry_ids[(static_cast<size_t>(c) * kNumTags + t) * leaves_per_cluster + l];
              if (id == kMissingSeedId) continue;
              if (id >= n_base || ((id >> 20u) != 0u)) {
                throw std::runtime_error("Out-of-range or packed ID in --entry-ids");
              }
              if (!use_generic_filter && (((h_base_masks[id] >> t) & 1ULL) == 0ULL)) {
                throw std::runtime_error("Tag-ineligible representative ID in --entry-ids");
              }
            }
          }
        }
        extra_guidance_index_bytes = static_cast<uint64_t>(h_centroids.size()) * sizeof(float) +
                                     static_cast<uint64_t>(h_entry_ids.size()) * sizeof(uint32_t);
      }
    }
    extra_guidance_index_bytes += twohop_cache_bytes;
    progress.actual_num_seeds = actual_num_seeds;
    progress.extra_guidance_index_bytes = extra_guidance_index_bytes;
    progress.has_extra_guidance_index_bytes = true;

    const auto t_load_1 = std::chrono::steady_clock::now();
    progress.load_host_ms = std::chrono::duration<double, std::milli>(t_load_1 - t_load_0).count();
    progress.has_load_host_ms = true;

    // 2. Build static index structures & upload to GPU (outside timing)
    const auto t_setup_0 = std::chrono::steady_clock::now();
    std::array<uint32_t, kNumTags> tag_to_sig_mask{};
    std::vector<uint32_t> h_tag_bitsets;
    std::vector<uint32_t> h_global_tags_u32;
    std::vector<uint32_t> h_attr_bitplanes;
    std::vector<uint32_t> h_attr_freq;
    std::vector<uint64_t> h_graph64;
    std::vector<uint64_t> h_hop2_bloom64;
    std::vector<uint64_t> h_hop2_group_bloom64;
    navix_generic::HostBridgePositionMasks h_bridge_masks;
    navix_generic::HostBridgeEmptyRows h_bridge_empty;
    std::vector<uint8_t> h_bridge_return_slots;
    std::vector<navix_generic::QueryPredicateDesc> h_query_preds;
    uint32_t num_attrs = 0u;
    uint32_t words_per_attr = 0u;

    if (use_generic_filter) {
      if (o.bridge_position_masks != 0u || o.bridge_empty_pruning != 0u || o.bridge_return_pruning != 0u) {
        const auto mask_start = std::chrono::steady_clock::now();
        h_bridge_masks = navix_generic::build_bridge_position_masks(
            base_csr.indptr, base_csr.indices, base_csr.ncol, n_base, h_graph,
            static_cast<uint64_t>(o.bridge_mask_budget_mib) * 1024u * 1024u,
            o.bridge_mask_attribute_major != 0u);
        const uint64_t mask_bytes = static_cast<uint64_t>(h_bridge_masks.words.size() +
            h_bridge_masks.attribute_slots.size()) * sizeof(uint32_t);
        extra_guidance_index_bytes += mask_bytes;
        if (o.bridge_return_pruning != 0u) {
          h_bridge_return_slots = navix_generic::build_bridge_return_slots(h_graph, n_base);
          extra_guidance_index_bytes += h_bridge_return_slots.size();
          std::cout << "[BRIDGE_RETURN_BUILD] " << h_bridge_return_slots.size() << " bytes" << std::endl;
        }
        if (o.bridge_empty_pruning != 0u || o.bridge_return_pruning != 0u) {
          const uint64_t total_budget = static_cast<uint64_t>(o.bridge_mask_budget_mib) * 1024u * 1024u;
          h_bridge_empty = navix_generic::build_bridge_empty_rows(
              h_graph, n_base, h_base_num_attrs, num_num_cols, total_budget - mask_bytes);
          const uint64_t summary_bytes = h_bridge_empty.valid_slots.size() * sizeof(uint32_t) +
              h_bridge_empty.numeric_bounds.size() * sizeof(navix_generic::NumericBounds<float>);
          extra_guidance_index_bytes += summary_bytes;
          std::cout << "[BRIDGE_EMPTY_BUILD] " << summary_bytes << " bytes, "
                    << h_bridge_empty.numeric_columns << " numeric columns" << std::endl;
        }
        std::cout << "[BRIDGE_MASK_BUILD] {\"slots\":" << h_bridge_masks.num_slots
                  << ",\"bytes\":" << mask_bytes << ",\"build_ms\":"
                  << std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - mask_start).count() << "}\n";
      }
      uint32_t bloom_k12 = 2u, bloom_k32 = 3u;
      build_generic_base_attrs_and_annotate_graph(
          base_csr, n_base, o.edge_bits, o.hop2_bloom != 0u, o.hop2_group_size,
          num_attrs, words_per_attr, bloom_k12, bloom_k32,
          h_attr_bitplanes, h_attr_freq, h_graph, h_graph64, h_hop2_bloom64,
          h_hop2_group_bloom64);
      if (!o.query_dnf.empty()) {
        read_query_dnf_strict(
            o.query_dnf, global_tag_rows, n_base, num_attrs, num_num_cols,
            h_attr_freq, bloom_k12, bloom_k32, h_query_preds);
      } else {
        build_generic_query_predicates(
            query_csr, global_tag_rows, n_base, num_attrs, h_attr_freq, cat_mode_u32,
            bloom_k12, bloom_k32, range_clauses_per_query, h_query_ranges, h_query_preds);
      }
      o.effective_sig_flags = 1u;
      h_tag_bitsets.assign(1u, 0u);
      h_global_tags_u32.assign(global_tag_rows, 0u);
      // Populate first tag for optional compatibility if legacy --entry-ids was passed in generic mode
      if (!h_entry_ids.empty() && o.query_dnf.empty()) {
        for (uint32_t q = 0u; q < global_tag_rows; ++q) {
          if (query_csr.indptr[q] < query_csr.indptr[q + 1]) {
            const uint32_t t = static_cast<uint32_t>(query_csr.indices[query_csr.indptr[q]]);
            if (t < kNumTags) h_global_tags_u32[q] = t;
          }
        }
      }
      extra_guidance_index_bytes +=
          static_cast<uint64_t>(h_hop2_bloom64.size() + h_hop2_group_bloom64.size()) * sizeof(uint64_t);
      progress.extra_guidance_index_bytes = extra_guidance_index_bytes;
    } else {
      const bool all_single_tag = build_tag_to_sig_table_and_annotate_graph(
          h_base_masks, n_base, tag_to_sig_mask, h_graph, o.sig_mode);
      uint32_t effective_sig_flags = 0u;
      if (o.sig_mode == 1u) {
        effective_sig_flags = 1u;
      } else if (o.sig_mode == 2u) {
        effective_sig_flags = all_single_tag ? 3u : 1u;
      }
      o.effective_sig_flags = effective_sig_flags;
      build_padded_tag_bitsets_and_global_tags(
          h_base_masks, h_query_masks, n_base, global_tag_rows, h_tag_bitsets, h_global_tags_u32);
    }

    if (o.local_lookup != 0u) {
      if (use_generic_filter) {
        h_region_tile_tag_summaries.assign(h_region_tile_offsets.back(), 0ULL);
        for (uint32_t r = 0u; r < region_count; ++r) {
          for (uint32_t tile_id = h_region_tile_offsets[r];
               tile_id < h_region_tile_offsets[r + 1u]; ++tile_id) {
            const uint32_t tile_begin = h_region_tile_row_offsets[tile_id];
            const uint32_t tile_end = h_region_tile_row_offsets[tile_id + 1u];
            uint64_t summary = 0ULL;
            for (uint32_t pos = tile_begin; pos < tile_end; ++pos) {
              const uint32_t id = h_region_members[pos];
              const int64_t attr_begin = base_csr.indptr[id];
              const int64_t attr_end = base_csr.indptr[id + 1u];
              for (int64_t ai = attr_begin; ai < attr_end; ++ai) {
                summary |= navix_generic::generic_attr_hop2_bit64(
                    static_cast<uint32_t>(base_csr.indices[static_cast<size_t>(ai)]), num_attrs);
              }
            }
            h_region_tile_tag_summaries[tile_id] = summary;
          }
        }
      } else {
        h_region_tile_tag_summaries.assign(h_region_tile_offsets.back(), 0ULL);
        for (uint32_t r = 0u; r < region_count; ++r) {
          for (uint32_t tile_id = h_region_tile_offsets[r];
               tile_id < h_region_tile_offsets[r + 1u]; ++tile_id) {
            const uint32_t tile_begin = h_region_tile_row_offsets[tile_id];
            const uint32_t tile_end = h_region_tile_row_offsets[tile_id + 1u];
            uint64_t summary = 0ULL;
            for (uint32_t pos = tile_begin; pos < tile_end; ++pos) {
              summary |= h_base_masks[h_region_members[pos]];
            }
            h_region_tile_tag_summaries[tile_id] = summary;
          }
        }
      }
      extra_guidance_index_bytes +=
          static_cast<uint64_t>(h_region_offsets.size() + h_region_members.size() +
                                h_node_regions.size() + h_region_tile_offsets.size() +
                                h_region_tile_row_offsets.size()) * sizeof(uint32_t) +
          static_cast<uint64_t>(h_region_tile_tag_summaries.size()) * sizeof(uint64_t);
      progress.extra_guidance_index_bytes = extra_guidance_index_bytes;
    }

    // Retain the centroid-ordered routing view across a physical permutation.
    // Only attributes and IDs are duplicated. Vector storage has one copy.
    std::vector<uint32_t> h_seed_view_map;
    std::vector<uint32_t> h_result_id_map;
    std::vector<uint32_t> h_seed_view_planes;
    std::vector<float> h_seed_view_numeric;
    if (!o.seed_view_map.empty()) {
      load_exact_raw_file(o.seed_view_map, n_base, h_seed_view_map, "--seed-view-map");
      std::vector<uint8_t> seen(n_base, 0u);
      h_result_id_map.resize(n_base);
      h_seed_view_planes.assign(h_attr_bitplanes.size(), 0u);
      h_seed_view_numeric.resize(h_base_num_attrs.size());
      for (uint32_t row = 0u; row < n_base; ++row) {
        const uint32_t physical = h_seed_view_map[row];
        if (physical >= n_base || seen[physical] != 0u) {
          throw std::runtime_error("--seed-view-map must be a permutation of base IDs");
        }
        seen[physical] = 1u;
        h_result_id_map[physical] = row;
        for (int64_t ai = base_csr.indptr[physical]; ai < base_csr.indptr[physical + 1u]; ++ai) {
          const uint32_t attr = static_cast<uint32_t>(base_csr.indices[ai]);
          h_seed_view_planes[static_cast<size_t>(attr) * words_per_attr + (row >> 5u)] |= 1u << (row & 31u);
        }
        for (uint32_t col = 0u; col < num_num_cols; ++col) {
          h_seed_view_numeric[static_cast<size_t>(col) * n_base + row] =
              h_base_num_attrs[static_cast<size_t>(col) * n_base + physical];
        }
      }
    }
    const bool region_members_contiguous = !h_region_members.empty() &&
        std::is_sorted(h_region_members.begin(), h_region_members.end());
    std::vector<uint32_t> h_region_tile_bitplanes;
    if (o.local_exact_masks != 0u && !region_members_contiguous) {
      const uint32_t tiles = h_region_tile_offsets.back();
      h_region_tile_bitplanes.assign(static_cast<size_t>(num_attrs) * tiles, 0u);
      for (uint32_t tile = 0u; tile < tiles; ++tile) {
        const uint32_t begin = h_region_tile_row_offsets[tile];
        const uint32_t end = h_region_tile_row_offsets[tile + 1u];
        for (uint32_t pos = begin; pos < end; ++pos) {
          const uint32_t row = h_region_members[pos];
          for (int64_t ai = base_csr.indptr[row]; ai < base_csr.indptr[row + 1u]; ++ai) {
            const uint32_t attr = static_cast<uint32_t>(base_csr.indices[ai]);
            h_region_tile_bitplanes[static_cast<size_t>(attr) * tiles + tile] |= 1u << (pos - begin);
          }
        }
      }
    }
    extra_guidance_index_bytes += static_cast<uint64_t>(h_seed_view_map.size() + h_result_id_map.size() +
        h_seed_view_planes.size() + h_region_tile_bitplanes.size()) * sizeof(uint32_t) +
        static_cast<uint64_t>(h_seed_view_numeric.size()) * sizeof(float);
    progress.extra_guidance_index_bytes = extra_guidance_index_bytes;

    StreamT stream;
    DeviceT<float> d_base(h_base_vecs.size());
    DeviceT<uint64_t> d_base_masks(h_base_masks.size());
    DeviceT<uint32_t> d_graph(h_graph.size());
    DeviceT<uint64_t> d_graph64(!h_graph64.empty() ? h_graph64.size() : 1u);
    DeviceT<uint64_t> d_hop2_bloom64(!h_hop2_bloom64.empty() ? h_hop2_bloom64.size() : 1u);
    DeviceT<uint64_t> d_hop2_group_bloom64(
        !h_hop2_group_bloom64.empty() ? h_hop2_group_bloom64.size() : 1u);
    const size_t bridge_trace_slots = o.bridge_visit_trace != 0u ?
        static_cast<size_t>(o.queries) * o.cap * 128u : 0u;
    DeviceT<navix_generic::BridgeVisit> d_bridge_visits(std::max<size_t>(1u, bridge_trace_slots));
#if NAVIX_BRIDGE_VISIT_TRACE
    DeviceT<navix_generic::BridgeVisitOrigin> d_bridge_origins(std::max<size_t>(1u, bridge_trace_slots));
#endif
    DeviceT<uint32_t> d_bridge_candidates_before(std::max<size_t>(1u, bridge_trace_slots));
    DeviceT<uint32_t> d_bridge_candidates_after(std::max<size_t>(1u, bridge_trace_slots));
    DeviceT<uint8_t> d_bridge_return_slots(std::max<size_t>(1u, h_bridge_return_slots.size()));
    DeviceT<uint32_t> d_bridge_valid_slots(std::max<size_t>(1u, h_bridge_empty.valid_slots.size()));
    DeviceT<navix_generic::NumericBounds<float>> d_bridge_numeric_bounds(
        std::max<size_t>(1u, h_bridge_empty.numeric_bounds.size()));
    DeviceT<uint32_t> d_bridge_mask_words(std::max<size_t>(1u, h_bridge_masks.words.size()));
    DeviceT<uint32_t> d_bridge_mask_slots(std::max<size_t>(1u, h_bridge_masks.attribute_slots.size()));
    DeviceT<uint32_t> d_tag_bitsets(h_tag_bitsets.size());

    DeviceT<uint32_t> d_attr_bitplanes(!h_attr_bitplanes.empty() ? h_attr_bitplanes.size() : 1u);
    DeviceT<float> d_base_num_attrs(!h_base_num_attrs.empty() ? h_base_num_attrs.size() : 1u);
    DeviceT<navix_generic::QueryPredicateDesc> d_query_preds(use_generic_filter ? global_tag_rows : 1u);
    DeviceT<uint32_t> d_cluster_offsets(!h_cluster_offsets.empty() ? h_cluster_offsets.size() : 1u);
    DeviceT<uint32_t> d_region_offsets(!h_region_offsets.empty() ? h_region_offsets.size() : 1u);
    DeviceT<uint32_t> d_region_members(!h_region_members.empty() ? h_region_members.size() : 1u);
    DeviceT<uint32_t> d_node_regions(!h_node_regions.empty() ? h_node_regions.size() : 1u);
    DeviceT<uint32_t> d_region_tile_offsets(!h_region_tile_offsets.empty() ? h_region_tile_offsets.size() : 1u);
    DeviceT<uint32_t> d_region_tile_row_offsets(
        !h_region_tile_row_offsets.empty() ? h_region_tile_row_offsets.size() : 1u);
    DeviceT<uint64_t> d_region_tile_tag_summaries(
        !h_region_tile_tag_summaries.empty() ? h_region_tile_tag_summaries.size() : 1u);
    DeviceT<uint32_t> d_region_tile_bitplanes(std::max<size_t>(1u, h_region_tile_bitplanes.size()));
    DeviceT<uint32_t> d_seed_view_map(std::max<size_t>(1u, h_seed_view_map.size()));
    DeviceT<uint32_t> d_result_id_map(std::max<size_t>(1u, h_result_id_map.size()));
    DeviceT<uint32_t> d_seed_view_planes(std::max<size_t>(1u, h_seed_view_planes.size()));
    DeviceT<float> d_seed_view_numeric(std::max<size_t>(1u, h_seed_view_numeric.size()));
    DeviceT<uint64_t> d_twohop_offsets(!h_twohop_offsets.empty() ? h_twohop_offsets.size() : 1u);
    DeviceT<uint32_t> d_twohop_candidate_ids(
        !h_twohop_candidate_ids.empty() ? h_twohop_candidate_ids.size() : 1u);
    DeviceT<uint64_t> d_twohop_group_offsets(
        !h_twohop_group_offsets.empty() ? h_twohop_group_offsets.size() : 1u);
    DeviceT<uint64_t> d_twohop_group_tag_summaries(
        !h_twohop_group_tag_summaries.empty() ? h_twohop_group_tag_summaries.size() : 1u);

    DeviceT<float> d_queries(static_cast<size_t>(o.queries) * kDim);
    DeviceT<uint32_t> d_query_tags(global_tag_rows);
    DeviceT<uint32_t> d_query_sig_masks(global_tag_rows);
    DeviceT<uint64_t> d_query_masks(global_tag_rows);
    DeviceT<int32_t> d_slice_tags_i32((o.seed_mode == "guided" && o.seeds_file.empty()) ? o.queries : 1u);

    DeviceT<float> d_centroids(!h_centroids.empty() ? h_centroids.size() : 1u);
    DeviceT<uint32_t> d_entry_ids(!h_entry_ids.empty() ? h_entry_ids.size() : 1u);
    DeviceT<uint16_t> d_routes((o.seed_mode == "guided" && o.seeds_file.empty()) ? static_cast<size_t>(o.queries) * kGuidedSeedStride : 1u);
    DeviceT<uint32_t> d_seeds(actual_num_seeds > 0u ? static_cast<size_t>(o.queries) * actual_num_seeds : 1u);

    CUDA(cudaMemcpyAsync(d_base.ptr, h_base_vecs.data(), d_base.count * sizeof(float), cudaMemcpyHostToDevice, stream.value));
    if (!h_region_tile_bitplanes.empty()) {
      CUDA(cudaMemcpyAsync(d_region_tile_bitplanes.ptr, h_region_tile_bitplanes.data(),
          h_region_tile_bitplanes.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream.value));
    }
    if (!h_seed_view_map.empty()) {
      CUDA(cudaMemcpyAsync(d_seed_view_map.ptr, h_seed_view_map.data(),
          h_seed_view_map.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream.value));
      CUDA(cudaMemcpyAsync(d_result_id_map.ptr, h_result_id_map.data(),
          h_result_id_map.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream.value));
      CUDA(cudaMemcpyAsync(d_seed_view_planes.ptr, h_seed_view_planes.data(),
          h_seed_view_planes.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream.value));
    }
    if (!h_seed_view_numeric.empty()) {
      CUDA(cudaMemcpyAsync(d_seed_view_numeric.ptr, h_seed_view_numeric.data(),
          h_seed_view_numeric.size() * sizeof(float), cudaMemcpyHostToDevice, stream.value));
    }
    CUDA(cudaMemcpyAsync(d_base_masks.ptr, h_base_masks.data(), d_base_masks.count * sizeof(uint64_t), cudaMemcpyHostToDevice, stream.value));
    CUDA(cudaMemcpyAsync(d_graph.ptr, h_graph.data(), d_graph.count * sizeof(uint32_t), cudaMemcpyHostToDevice, stream.value));
    if (!h_graph64.empty()) {
      CUDA(cudaMemcpyAsync(d_graph64.ptr, h_graph64.data(), h_graph64.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream.value));
    }
    if (!h_bridge_return_slots.empty()) {
      CUDA(cudaMemcpyAsync(d_bridge_return_slots.ptr, h_bridge_return_slots.data(),
          h_bridge_return_slots.size(), cudaMemcpyHostToDevice, stream.value));
    }
    if (!h_bridge_empty.valid_slots.empty()) {
      CUDA(cudaMemcpyAsync(d_bridge_valid_slots.ptr, h_bridge_empty.valid_slots.data(),
          h_bridge_empty.valid_slots.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream.value));
    }
    if (!h_bridge_empty.numeric_bounds.empty()) {
      CUDA(cudaMemcpyAsync(d_bridge_numeric_bounds.ptr, h_bridge_empty.numeric_bounds.data(),
          h_bridge_empty.numeric_bounds.size() * sizeof(navix_generic::NumericBounds<float>),
          cudaMemcpyHostToDevice, stream.value));
    }
    if (!h_bridge_masks.words.empty()) {
      CUDA(cudaMemcpyAsync(d_bridge_mask_words.ptr, h_bridge_masks.words.data(),
          h_bridge_masks.words.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream.value));
      CUDA(cudaMemcpyAsync(d_bridge_mask_slots.ptr, h_bridge_masks.attribute_slots.data(),
          h_bridge_masks.attribute_slots.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream.value));
    }
    if (!h_hop2_bloom64.empty()) {
      CUDA(cudaMemcpyAsync(d_hop2_bloom64.ptr, h_hop2_bloom64.data(), h_hop2_bloom64.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream.value));
    }
    if (!h_hop2_group_bloom64.empty()) {
      CUDA(cudaMemcpyAsync(d_hop2_group_bloom64.ptr, h_hop2_group_bloom64.data(),
                           h_hop2_group_bloom64.size() * sizeof(uint64_t),
                           cudaMemcpyHostToDevice, stream.value));
    }
    CUDA(cudaMemcpyAsync(d_tag_bitsets.ptr, h_tag_bitsets.data(), d_tag_bitsets.count * sizeof(uint32_t), cudaMemcpyHostToDevice, stream.value));

    if (!h_attr_bitplanes.empty()) {
      CUDA(cudaMemcpyAsync(d_attr_bitplanes.ptr, h_attr_bitplanes.data(), h_attr_bitplanes.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream.value));
    }
    if (!h_base_num_attrs.empty()) {
      CUDA(cudaMemcpyAsync(d_base_num_attrs.ptr, h_base_num_attrs.data(), h_base_num_attrs.size() * sizeof(float), cudaMemcpyHostToDevice, stream.value));
    }
    if (!h_centroids.empty()) {
      CUDA(cudaMemcpyAsync(d_centroids.ptr, h_centroids.data(), h_centroids.size() * sizeof(float), cudaMemcpyHostToDevice, stream.value));
    }
    if (!h_entry_ids.empty()) {
      CUDA(cudaMemcpyAsync(d_entry_ids.ptr, h_entry_ids.data(), h_entry_ids.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream.value));
    }
    if (!h_cluster_offsets.empty()) {
      CUDA(cudaMemcpyAsync(d_cluster_offsets.ptr, h_cluster_offsets.data(), h_cluster_offsets.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream.value));
    }
    if (!h_region_offsets.empty()) {
      CUDA(cudaMemcpyAsync(d_region_offsets.ptr, h_region_offsets.data(), h_region_offsets.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream.value));
      CUDA(cudaMemcpyAsync(d_region_members.ptr, h_region_members.data(), h_region_members.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream.value));
      CUDA(cudaMemcpyAsync(d_node_regions.ptr, h_node_regions.data(), h_node_regions.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream.value));
      CUDA(cudaMemcpyAsync(d_region_tile_offsets.ptr, h_region_tile_offsets.data(), h_region_tile_offsets.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream.value));
      CUDA(cudaMemcpyAsync(d_region_tile_row_offsets.ptr, h_region_tile_row_offsets.data(), h_region_tile_row_offsets.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream.value));
    }
    if (!h_region_tile_tag_summaries.empty()) {
      CUDA(cudaMemcpyAsync(d_region_tile_tag_summaries.ptr, h_region_tile_tag_summaries.data(), h_region_tile_tag_summaries.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream.value));
    }
    if (!h_twohop_offsets.empty()) {
      CUDA(cudaMemcpyAsync(d_twohop_offsets.ptr, h_twohop_offsets.data(),
                           h_twohop_offsets.size() * sizeof(uint64_t),
                           cudaMemcpyHostToDevice, stream.value));
      CUDA(cudaMemcpyAsync(d_twohop_candidate_ids.ptr, h_twohop_candidate_ids.data(),
                           h_twohop_candidate_ids.size() * sizeof(uint32_t),
                           cudaMemcpyHostToDevice, stream.value));
      CUDA(cudaMemcpyAsync(d_twohop_group_offsets.ptr, h_twohop_group_offsets.data(),
                           h_twohop_group_offsets.size() * sizeof(uint64_t),
                           cudaMemcpyHostToDevice, stream.value));
      CUDA(cudaMemcpyAsync(d_twohop_group_tag_summaries.ptr,
                           h_twohop_group_tag_summaries.data(),
                           h_twohop_group_tag_summaries.size() * sizeof(uint64_t),
                           cudaMemcpyHostToDevice, stream.value));
    }
    if (!h_manual_seeds.empty()) {
      CUDA(cudaMemcpyAsync(d_seeds.ptr, h_manual_seeds.data(), h_manual_seeds.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream.value));
    }

    DescriptorT host_desc(d_base.ptr, n_base, kDim, kDim);
    DeviceT<DescriptorT> d_desc(1);
    CUDA(cudaMemcpyAsync(d_desc.ptr, &host_desc, sizeof(host_desc), cudaMemcpyHostToDevice, stream.value));

    DeviceT<uint32_t> d_next_query(1);
    DeviceT<uint32_t> d_ids(static_cast<size_t>(o.queries) * 10u);
    DeviceT<float> d_dists(static_cast<size_t>(o.queries) * 10u);
    DeviceT<uint32_t> d_iters(o.queries);
    DeviceT<uint32_t> d_visited(static_cast<size_t>(o.persistent_workers) * (1u << o.hash_bitlen));

    PinnedT<float> hp_queries(static_cast<size_t>(o.queries) * kDim);
    PinnedT<uint32_t> hp_query_tags(global_tag_rows);
    PinnedT<uint32_t> hp_query_sig_masks(global_tag_rows);
    PinnedT<uint64_t> hp_query_masks(global_tag_rows);
    PinnedT<navix_generic::QueryPredicateDesc> hp_query_preds(use_generic_filter ? global_tag_rows : 1u);
    PinnedT<int32_t> hp_slice_tags_i32((o.seed_mode == "guided" && o.seeds_file.empty()) ? o.queries : 1u);
    PinnedT<uint32_t> hp_ids(static_cast<size_t>(o.queries) * 10u);
    PinnedT<float> hp_dists(static_cast<size_t>(o.queries) * 10u);
    PinnedT<uint32_t> hp_iters(o.queries);

    std::memcpy(hp_queries.ptr, h_query_vecs.data(), h_query_vecs.size() * sizeof(float));
    std::memcpy(hp_query_tags.ptr, h_global_tags_u32.data(), h_global_tags_u32.size() * sizeof(uint32_t));
    std::memcpy(hp_query_masks.ptr, h_query_masks.data(), h_query_masks.size() * sizeof(uint64_t));
    if (use_generic_filter) {
      std::memcpy(hp_query_preds.ptr, h_query_preds.data(), h_query_preds.size() * sizeof(navix_generic::QueryPredicateDesc));
    }

    const bool use_guidance_kernel = (o.seed_mode == "guided" && o.seeds_file.empty());
    const bool use_generic_guidance = use_guidance_kernel && !h_cluster_offsets.empty();
    const bool use_online_schedule = (o.online_query_schedule != 0u);
    DeviceT<uint16_t> d_cluster_rank(use_online_schedule ? kNumClusters : 1u);
    DeviceT<uint32_t> d_sorted_qids(use_online_schedule ? o.queries : 1u);
    if (use_online_schedule) {
      if constexpr (detail::has_compute_centroid_svd_ranks_host<HooksT>::value &&
                    detail::has_launch_online_query_schedule<HooksT>::value) {
        if (h_centroids.empty() || !use_guidance_kernel) {
          throw std::runtime_error("--online-query-schedule 1 requires routed --centroids");
        }
        std::vector<uint16_t> h_cluster_rank;
        HooksT::compute_centroid_svd_ranks_host(h_centroids.data(), kNumClusters, kDim, h_cluster_rank);
        if (h_cluster_rank.size() != kNumClusters) {
          throw std::runtime_error("compute_centroid_svd_ranks_host returned unexpected rank count");
        }
        CUDA(cudaMemcpyAsync(
            d_cluster_rank.ptr, h_cluster_rank.data(),
            static_cast<size_t>(kNumClusters) * sizeof(uint16_t),
            cudaMemcpyHostToDevice, stream.value));
        if constexpr (detail::has_prepare_online_query_schedule<HooksT>::value) {
          CUDA(HooksT::prepare_online_query_schedule(o.queries, d_sorted_qids.ptr, stream.value));
        }
      } else {
        throw std::runtime_error("--online-query-schedule 1 is not supported by this binary arm");
      }
    }

    navix_generic::GenericFilterData generic_filter_data{};
    if (use_generic_filter) {
      generic_filter_data.attr_bitplanes = d_attr_bitplanes.ptr;
      generic_filter_data.base_num_attrs = !h_base_num_attrs.empty() ? d_base_num_attrs.ptr : nullptr;
      generic_filter_data.query_preds = d_query_preds.ptr;
      generic_filter_data.graph64 = !h_graph64.empty() ? d_graph64.ptr : nullptr;
      generic_filter_data.hop2_bloom64 =
          (o.hop2_bloom != 0u && !h_hop2_bloom64.empty()) ? d_hop2_bloom64.ptr : nullptr;
      generic_filter_data.hop2_group_bloom64 =
          !h_hop2_group_bloom64.empty() ? d_hop2_group_bloom64.ptr : nullptr;
      generic_filter_data.hop2_group_row_bloom64 =
          (o.hop2_group_size != 0u && !h_hop2_bloom64.empty())
              ? d_hop2_bloom64.ptr
              : nullptr;
      generic_filter_data.hop2_group_size = o.hop2_group_size;
      if (o.hop2_group_size == 4u) {
        generic_filter_data.hop2_group_shift = 2u;
      } else if (o.hop2_group_size == 8u) {
        generic_filter_data.hop2_group_shift = 3u;
      } else if (o.hop2_group_size == 16u) {
        generic_filter_data.hop2_group_shift = 4u;
      }
      generic_filter_data.n_base = n_base;
      generic_filter_data.num_attrs = num_attrs;
      generic_filter_data.words_per_attr = words_per_attr;
      generic_filter_data.num_num_cols = num_num_cols;
      generic_filter_data.use_edge64 = (!h_graph64.empty()) ? 1u : 0u;
    }

    auto seed_filter_data = generic_filter_data;
    if (!h_seed_view_map.empty()) {
      seed_filter_data.seed_view_ids = d_seed_view_map.ptr;
      seed_filter_data.attr_bitplanes = d_seed_view_planes.ptr;
      seed_filter_data.base_num_attrs = h_seed_view_numeric.empty() ? nullptr : d_seed_view_numeric.ptr;
    }

    // Optional Trace-only allocations
    typename HooksT::TraceBuffers trace_bufs(o.queries, arm.compiled_trace_enabled);
    FilterCtxT host_ctx = HooksT::make_filter_ctx(
        d_base_masks.ptr,
        d_query_masks.ptr,
        d_tag_bitsets.ptr,
        d_query_tags.ptr,
        d_query_sig_masks.ptr,
        o,
        d_next_query.ptr,
        trace_bufs,
        use_online_schedule ? d_sorted_qids.ptr : nullptr,
        generic_filter_data,
        use_generic_filter ? 1u : 0u);
    host_ctx.bridge_masks.words = h_bridge_masks.words.empty() ? nullptr : d_bridge_mask_words.ptr;
    host_ctx.bridge_masks.attribute_slots = h_bridge_masks.attribute_slots.empty() ? nullptr : d_bridge_mask_slots.ptr;
    host_ctx.bridge_masks.num_slots = h_bridge_masks.num_slots;
    host_ctx.bridge_masks.mode = (o.bridge_empty_pruning != 0u || o.bridge_return_pruning != 0u) ? 1u : o.bridge_position_masks;
    host_ctx.bridge_empty_rows.enabled = o.bridge_empty_pruning | o.bridge_return_pruning;
    host_ctx.bridge_empty_rows.return_pruning = o.bridge_return_pruning;
    host_ctx.bridge_empty_rows.queue_compaction = o.bridge_queue_compaction;
    host_ctx.bridge_empty_rows.return_slots = h_bridge_return_slots.empty() ? nullptr : d_bridge_return_slots.ptr;
    host_ctx.bridge_empty_rows.valid_slots = h_bridge_empty.valid_slots.empty() ? nullptr : d_bridge_valid_slots.ptr;
    host_ctx.bridge_empty_rows.numeric_bounds = h_bridge_empty.numeric_bounds.empty() ? nullptr : d_bridge_numeric_bounds.ptr;
    host_ctx.bridge_empty_rows.numeric_columns = h_bridge_empty.numeric_columns;
    host_ctx.bridge_visit_trace.visits = bridge_trace_slots == 0u ? nullptr : d_bridge_visits.ptr;
#if NAVIX_BRIDGE_VISIT_TRACE
    host_ctx.bridge_visit_trace.origins = bridge_trace_slots == 0u ? nullptr : d_bridge_origins.ptr;
#endif
    host_ctx.bridge_visit_trace.candidates_before = d_bridge_candidates_before.ptr;
    host_ctx.bridge_visit_trace.candidates_after = d_bridge_candidates_after.ptr;
    host_ctx.bridge_visit_trace.iterations = o.cap;
    host_ctx.bridge_masks.attribute_major = o.bridge_mask_attribute_major;
    host_ctx.result_id_map = h_result_id_map.empty() ? nullptr : d_result_id_map.ptr;
    if (o.region_layout != "none") {
      host_ctx.region_offsets = d_region_offsets.ptr;
      host_ctx.region_members = d_region_members.ptr;
      host_ctx.node_regions = d_node_regions.ptr;
      host_ctx.region_tile_offsets = d_region_tile_offsets.ptr;
      host_ctx.region_tile_row_offsets = d_region_tile_row_offsets.ptr;
      host_ctx.region_tile_tag_summaries = h_region_tile_tag_summaries.empty()
          ? nullptr : d_region_tile_tag_summaries.ptr;
      host_ctx.region_count = region_count;
      host_ctx.region_local_lookup = o.local_lookup;
      host_ctx.region_local_tile_budget = o.local_tile_budget;
      host_ctx.region_bridge_threshold = o.local_bridge_threshold;
      host_ctx.region_tile_bitplanes = h_region_tile_bitplanes.empty() ? nullptr : d_region_tile_bitplanes.ptr;
      host_ctx.region_tile_count = h_region_tile_offsets.back();
      host_ctx.region_members_contiguous = region_members_contiguous ? 1u : 0u;
      host_ctx.region_exact_masks = o.local_exact_masks;
    }
    if (!h_twohop_offsets.empty()) {
      host_ctx.twohop_offsets = d_twohop_offsets.ptr;
      host_ctx.twohop_candidate_ids = d_twohop_candidate_ids.ptr;
      host_ctx.twohop_group_offsets = d_twohop_group_offsets.ptr;
      host_ctx.twohop_group_tag_summaries = d_twohop_group_tag_summaries.ptr;
      host_ctx.twohop_feature_cache_enabled = 1u;
      host_ctx.twohop_feature_tile_size = 16u;
    }
    DeviceT<FilterCtxT> d_ctx(1);
    CUDA(cudaMemcpyAsync(d_ctx.ptr, &host_ctx, sizeof(host_ctx), cudaMemcpyHostToDevice, stream.value));
    CUDA(cudaStreamSynchronize(stream.value));
    const auto t_setup_1 = std::chrono::steady_clock::now();
    progress.setup_index_ms = std::chrono::duration<double, std::milli>(t_setup_1 - t_setup_0).count();
    progress.has_setup_index_ms = true;

    const uint32_t min_valid = static_cast<uint32_t>(std::ceil(o.threshold * 32.0f));
    EventT ev_start, ev_stop;
    std::atomic<bool> scratch_in_flight{false};

    const uint32_t* active_seed_ptr =
        (o.seed_mode == "guided" && (!h_manual_seeds.empty() || use_guidance_kernel) && actual_num_seeds > 0u)
            ? d_seeds.ptr
            : nullptr;
    if (o.seed_mode == "none" || actual_num_seeds == 0u) active_seed_ptr = nullptr;

    auto run_single_pass = [&](bool record_timing, uint32_t rep_idx, RepTiming& out_t) {
      execute_shared_request_pass<HooksT, DeviceT, PinnedT, StreamT, EventT, DescriptorT, FilterCtxT>(
          scratch_in_flight, record_timing, rep_idx, out_t,
          use_guidance_kernel, global_tag_rows, o, tag_to_sig_mask, n_base, min_valid, shared_bytes,
          active_seed_ptr, actual_num_seeds, stream, ev_start, ev_stop, progress,
          d_queries, d_query_tags, d_query_sig_masks, d_query_masks, d_slice_tags_i32,
          d_centroids, d_entry_ids, d_routes, d_seeds, d_next_query,
          d_ids, d_dists, d_graph, d_visited, d_iters, d_desc, d_ctx,
          hp_queries, hp_query_tags, hp_query_sig_masks, hp_query_masks, hp_slice_tags_i32,
          hp_ids, hp_dists, leaves_per_cluster,
          use_online_schedule, d_cluster_rank.ptr, d_sorted_qids.ptr,
          use_generic_filter, use_generic_guidance,
          !h_cluster_offsets.empty() ? d_cluster_offsets.ptr : nullptr,
          &seed_filter_data,
          use_generic_filter ? hp_query_preds.ptr : nullptr,
          use_generic_filter ? d_query_preds.ptr : nullptr);
    };

    if (o.timing_mode == "original-search") {
      derive_and_upload_shared_request_inputs<DeviceT, PinnedT>(
          true, global_tag_rows, o, use_guidance_kernel, tag_to_sig_mask,
          hp_queries, hp_query_tags, hp_query_sig_masks, hp_query_masks, hp_slice_tags_i32,
          d_queries, d_query_tags, d_query_sig_masks, d_query_masks, d_slice_tags_i32, stream.value,
          use_generic_filter, use_generic_guidance,
          use_generic_filter ? hp_query_preds.ptr : nullptr,
          use_generic_filter ? d_query_preds.ptr : nullptr);
      CUDA(cudaStreamSynchronize(stream.value));
    }

    for (uint32_t w = 0; w < o.warmup; ++w) {
      RepTiming unused{};
      run_single_pass(false, w, unused);
      progress.warmup_passes_completed += 1u;
    }

    std::ofstream f_all_ids(o.output / "repetitions_ids.u32", std::ios::binary | std::ios::trunc);
    std::ofstream f_all_dists(o.output / "repetitions_dists.f32", std::ios::binary | std::ios::trunc);
    std::ofstream f_all_iters(o.output / "repetitions_iters.u32", std::ios::binary | std::ios::trunc);
    if (!f_all_ids || !f_all_dists || !f_all_iters) {
      throw std::runtime_error("Unable to open repetition output files");
    }

    std::vector<RepTiming> rep_timings;
    std::vector<double> caller_vec, resident_vec, orig_vec;
    for (uint32_t r = 0; r < o.repetitions; ++r) {
      RepTiming rt{};
      if (bridge_trace_slots != 0u) {
        CUDA(cudaMemsetAsync(d_bridge_visits.ptr, 0, bridge_trace_slots * sizeof(navix_generic::BridgeVisit), stream.value));
#if NAVIX_BRIDGE_VISIT_TRACE
        CUDA(cudaMemsetAsync(d_bridge_origins.ptr, 0, bridge_trace_slots * sizeof(navix_generic::BridgeVisitOrigin), stream.value));
#endif
        CUDA(cudaMemsetAsync(d_bridge_candidates_before.ptr, 255, bridge_trace_slots * sizeof(uint32_t), stream.value));
        CUDA(cudaMemsetAsync(d_bridge_candidates_after.ptr, 255, bridge_trace_slots * sizeof(uint32_t), stream.value));
        CUDA(cudaStreamSynchronize(stream.value));
      }
      run_single_pass(true, r, rt);
      if (o.timing_mode == "original-search") {
        CUDA(cudaMemcpyAsync(hp_ids.ptr, d_ids.ptr, d_ids.count * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream.value));
        CUDA(cudaMemcpyAsync(hp_dists.ptr, d_dists.ptr, d_dists.count * sizeof(float), cudaMemcpyDeviceToHost, stream.value));
      }
      // Always copy iteration diagnostics strictly outside request timing.
      CUDA(cudaMemcpyAsync(hp_iters.ptr, d_iters.ptr, d_iters.count * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream.value));
      CUDA(cudaStreamSynchronize(stream.value));

      f_all_ids.write(reinterpret_cast<const char*>(hp_ids.ptr), static_cast<std::streamsize>(hp_ids.count * sizeof(uint32_t)));
      f_all_dists.write(reinterpret_cast<const char*>(hp_dists.ptr), static_cast<std::streamsize>(hp_dists.count * sizeof(float)));
      f_all_iters.write(reinterpret_cast<const char*>(hp_iters.ptr), static_cast<std::streamsize>(hp_iters.count * sizeof(uint32_t)));
      if (!f_all_ids || !f_all_dists || !f_all_iters) {
        throw std::runtime_error("Write failure on repetition binary stream");
      }
      progress.measured_passes_completed += 1u;
      rep_timings.push_back(rt);
      if (rt.has_complete) {
        caller_vec.push_back(rt.caller_ms);
        resident_vec.push_back(rt.resident_ms);
      }
      if (rt.has_orig) orig_vec.push_back(rt.orig_search_ms);
    }

    f_all_ids.flush(); f_all_dists.flush(); f_all_iters.flush();
    f_all_ids.close(); f_all_dists.close(); f_all_iters.close();
    if (!f_all_ids || !f_all_dists || !f_all_iters) {
      throw std::runtime_error("Close failure on repetition binary stream");
    }

    write_raw_checked(o.output / "final_ids.u32", hp_ids.ptr, hp_ids.count);
    write_raw_checked(o.output / "final_dists.f32", hp_dists.ptr, hp_dists.count);
    write_raw_checked(o.output / "iters.u32", hp_iters.ptr, hp_iters.count);
    if (o.dump_routed_seeds != 0u && active_seed_ptr != nullptr) {
      std::vector<uint32_t> routed_seeds(static_cast<size_t>(o.queries) * actual_num_seeds);
      CUDA(cudaMemcpyAsync(routed_seeds.data(), active_seed_ptr,
          routed_seeds.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream.value));
      CUDA(cudaStreamSynchronize(stream.value));
      write_raw_checked(o.output / "routed_seeds.u32", routed_seeds.data(), routed_seeds.size());
    }

    if (bridge_trace_slots != 0u) {
      std::vector<navix_generic::BridgeVisit> visits(bridge_trace_slots);
      CUDA(cudaMemcpy(visits.data(), d_bridge_visits.ptr,
          visits.size() * sizeof(navix_generic::BridgeVisit), cudaMemcpyDeviceToHost));
      write_raw_checked(o.output / "bridge_visits.bin", visits.data(), visits.size());
      visits.clear();
      visits.shrink_to_fit();
#if NAVIX_BRIDGE_VISIT_TRACE
      std::vector<navix_generic::BridgeVisitOrigin> origins(bridge_trace_slots);
      CUDA(cudaMemcpy(origins.data(), d_bridge_origins.ptr,
          origins.size() * sizeof(navix_generic::BridgeVisitOrigin), cudaMemcpyDeviceToHost));
      write_raw_checked(o.output / "bridge_visit_origins.bin", origins.data(), origins.size());
      origins.clear();
      origins.shrink_to_fit();
#endif
      std::vector<uint32_t> candidates(bridge_trace_slots);
      CUDA(cudaMemcpy(candidates.data(), d_bridge_candidates_before.ptr,
          candidates.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
      write_raw_checked(o.output / "bridge_candidates_before.u32", candidates.data(), candidates.size());
      CUDA(cudaMemcpy(candidates.data(), d_bridge_candidates_after.ptr,
          candidates.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
      write_raw_checked(o.output / "bridge_candidates_after.u32", candidates.data(), candidates.size());
    }
    std::vector<FileDigest> digests;
    for (const char* fn : {"repetitions_ids.u32", "repetitions_dists.f32", "repetitions_iters.u32", "final_ids.u32", "final_dists.f32", "iters.u32"}) {
      digests.push_back(hash_file(o.output / fn));
    }
    if (arm.compiled_trace_enabled) {
      HooksT::download_and_write_trace(o.output, trace_bufs, stream.value, digests);
    }

    write_timings_json_file(o.output, o, rep_timings, caller_vec, resident_vec, orig_vec);
    digests.push_back(hash_file(o.output / "timings.json"));
    write_run_manifest("COMPLETED", 0, "", digests);
    return 0;
  } catch (const std::exception& exc) {
    try {
      if (output_created) {
        write_run_manifest("FAILED", 1, exc.what(), {});
      }
    } catch (...) {}
    std::cerr << "FATAL ERROR: " << exc.what() << "\n";
    return 1;
  }
}

}  // namespace g0_guided_seeds_host
