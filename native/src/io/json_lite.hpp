#pragma once
// H-13: a small, strict JSON DOM parser for untrusted file headers (glTF). It replaces string
// scraping (`find("\"count\"")` matched keys in the wrong object, inside strings, or in nested
// extensions). Recursion is depth-limited, numbers are parsed locale-free with fast_float, and
// string escapes (including \u surrogate pairs) are decoded to UTF-8.
#include <fast_float/fast_float.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace cnori::json {

struct Value {
  enum class Type { Null, Bool, Number, String, Array, Object };
  Type type = Type::Null;
  bool boolean = false;
  double number = 0.0;
  std::string str;
  std::vector<Value> arr;
  std::vector<std::pair<std::string, Value>> obj;

  bool is_object() const noexcept { return type == Type::Object; }
  bool is_array() const noexcept { return type == Type::Array; }
  bool is_number() const noexcept { return type == Type::Number; }
  bool is_string() const noexcept { return type == Type::String; }

  /// Member `key` of an object (the first one if duplicated), or nullptr.
  const Value* get(std::string_view key) const noexcept {
    if (type != Type::Object) return nullptr;
    for (const auto& kv : obj) {
      if (kv.first == key) return &kv.second;
    }
    return nullptr;
  }
};

/// A non-negative integral number below 2^53 (an index, count, offset or length).
inline bool as_index(const Value* v, uint64_t& out) noexcept {
  if (!v || v->type != Value::Type::Number) return false;
  const double d = v->number;
  if (!(d >= 0.0) || d > 9007199254740992.0 || std::floor(d) != d) return false;
  out = static_cast<uint64_t>(d);
  return true;
}

/// Like as_index, but an absent value yields `def`.
inline bool as_index_or(const Value* v, uint64_t def, uint64_t& out) noexcept {
  if (!v) {
    out = def;
    return true;
  }
  return as_index(v, out);
}

class Parser {
public:
  static constexpr int kMaxDepth = 64;

  explicit Parser(std::string_view s) : s_(s) {}

  bool parse(Value& out) {
    skip_ws();
    if (!value(out, 0)) return false;
    skip_ws();
    return p_ == s_.size();
  }

private:
  std::string_view s_;
  size_t p_ = 0;

  void skip_ws() {
    while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\t' || s_[p_] == '\n' || s_[p_] == '\r')) ++p_;
  }

  bool literal(std::string_view word) {
    if (s_.substr(p_, word.size()) != word) return false;
    p_ += word.size();
    return true;
  }

  bool value(Value& v, int depth) {
    if (depth > kMaxDepth || p_ >= s_.size()) return false;
    const char c = s_[p_];
    if (c == '{') return object(v, depth);
    if (c == '[') return array(v, depth);
    if (c == '"') {
      v.type = Value::Type::String;
      return string(v.str);
    }
    if (c == 't') {
      v.type = Value::Type::Bool;
      v.boolean = true;
      return literal("true");
    }
    if (c == 'f') {
      v.type = Value::Type::Bool;
      return literal("false");
    }
    if (c == 'n') {
      v.type = Value::Type::Null;
      return literal("null");
    }
    return number(v);
  }

  bool object(Value& v, int depth) {
    v.type = Value::Type::Object;
    ++p_;
    skip_ws();
    if (p_ < s_.size() && s_[p_] == '}') {
      ++p_;
      return true;
    }
    for (;;) {
      skip_ws();
      if (p_ >= s_.size() || s_[p_] != '"') return false;
      std::pair<std::string, Value> kv;
      if (!string(kv.first)) return false;
      skip_ws();
      if (p_ >= s_.size() || s_[p_] != ':') return false;
      ++p_;
      skip_ws();
      if (!value(kv.second, depth + 1)) return false;
      v.obj.push_back(std::move(kv));
      skip_ws();
      if (p_ >= s_.size()) return false;
      if (s_[p_] == ',') {
        ++p_;
        continue;
      }
      if (s_[p_] == '}') {
        ++p_;
        return true;
      }
      return false;
    }
  }

  bool array(Value& v, int depth) {
    v.type = Value::Type::Array;
    ++p_;
    skip_ws();
    if (p_ < s_.size() && s_[p_] == ']') {
      ++p_;
      return true;
    }
    for (;;) {
      skip_ws();
      Value e;
      if (!value(e, depth + 1)) return false;
      v.arr.push_back(std::move(e));
      skip_ws();
      if (p_ >= s_.size()) return false;
      if (s_[p_] == ',') {
        ++p_;
        continue;
      }
      if (s_[p_] == ']') {
        ++p_;
        return true;
      }
      return false;
    }
  }

  bool number(Value& v) {
    const size_t b = p_;
    if (p_ < s_.size() && s_[p_] == '-') ++p_;
    const auto digits = [&] {
      const size_t d0 = p_;
      while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
      return p_ > d0;
    };
    if (!digits()) return false;
    if (p_ < s_.size() && s_[p_] == '.') {
      ++p_;
      if (!digits()) return false;
    }
    if (p_ < s_.size() && (s_[p_] == 'e' || s_[p_] == 'E')) {
      ++p_;
      if (p_ < s_.size() && (s_[p_] == '+' || s_[p_] == '-')) ++p_;
      if (!digits()) return false;
    }
    double d = 0.0;
    const auto r = fast_float::from_chars(s_.data() + b, s_.data() + p_, d);
    if (r.ec != std::errc{} || r.ptr != s_.data() + p_ || !std::isfinite(d)) return false;
    v.type = Value::Type::Number;
    v.number = d;
    return true;
  }

  static void put_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
      out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
      out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }

  bool hex4(uint32_t& out) {
    if (p_ + 4 > s_.size()) return false;
    out = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = s_[p_++];
      out <<= 4;
      if (c >= '0' && c <= '9') out |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') out |= static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') out |= static_cast<uint32_t>(c - 'A' + 10);
      else return false;
    }
    return true;
  }

  bool string(std::string& out) {
    ++p_;  // opening quote
    for (;;) {
      if (p_ >= s_.size()) return false;
      const char c = s_[p_++];
      if (c == '"') return true;
      if (static_cast<unsigned char>(c) < 0x20) return false;
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      if (p_ >= s_.size()) return false;
      const char e = s_[p_++];
      switch (e) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          uint32_t cp = 0;
          if (!hex4(cp)) return false;
          if (cp >= 0xD800 && cp <= 0xDBFF) {
            uint32_t lo = 0;
            if (p_ + 2 > s_.size() || s_[p_] != '\\' || s_[p_ + 1] != 'u') return false;
            p_ += 2;
            if (!hex4(lo) || lo < 0xDC00 || lo > 0xDFFF) return false;
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
            return false;
          }
          put_utf8(out, cp);
          break;
        }
        default: return false;
      }
    }
  }
};

inline bool parse(std::string_view text, Value& out) {
  Parser p(text);
  return p.parse(out);
}

}  // namespace cnori::json
