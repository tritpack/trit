// Whole-buffer C ABI over libzpaq for trit-bench.
#include <cstddef>
#include <exception>
#include <stdexcept>
#include <string>

#include "libzpaq.h"

void libzpaq::error(const char* msg) { throw std::runtime_error(msg); }

namespace {

class MemReader : public libzpaq::Reader {
 public:
  MemReader(const unsigned char* p, size_t n) : p_(p), end_(p + n) {}
  int get() override { return p_ < end_ ? *p_++ : -1; }
  int read(char* buf, int n) override {
    size_t k = static_cast<size_t>(end_ - p_);
    if (n < 0) n = 0;
    if (k > static_cast<size_t>(n)) k = static_cast<size_t>(n);
    for (size_t i = 0; i < k; ++i) buf[i] = static_cast<char>(p_[i]);
    p_ += k;
    return static_cast<int>(k);
  }

 private:
  const unsigned char* p_;
  const unsigned char* end_;
};

class StringWriter : public libzpaq::Writer {
 public:
  explicit StringWriter(std::string* s) : s_(s) {}
  void put(int c) override { s_->push_back(static_cast<char>(c)); }
  void write(const char* buf, int n) override { s_->append(buf, n); }

 private:
  std::string* s_;
};

}  // namespace

struct TritZpaqResult {
  std::string data;
  std::string error;
  bool ok = false;
};

template <class F>
static TritZpaqResult* run(F f) {
  TritZpaqResult* r = new (std::nothrow) TritZpaqResult;
  if (!r) return nullptr;
  try {
    f(r->data);
    r->ok = true;
  } catch (const std::exception& e) {
    r->error = e.what();
  } catch (...) {
    r->error = "unknown libzpaq error";
  }
  if (!r->ok) r->data.clear();
  return r;
}

extern "C" {

TritZpaqResult* trit_zpaq_compress(const unsigned char* in, size_t n,
                                   const char* method) {
  return run([&](std::string& out) {
    MemReader reader(in, n);
    StringWriter writer(&out);
    libzpaq::compress(&reader, &writer, method);
  });
}

// Like libzpaq::decompress, but non-empty input without a ZPAQ block is an error.
TritZpaqResult* trit_zpaq_decompress(const unsigned char* in, size_t n) {
  return run([&](std::string& out) {
    MemReader reader(in, n);
    StringWriter writer(&out);
    libzpaq::Decompresser d;
    d.setInput(&reader);
    d.setOutput(&writer);
    bool any = false;
    while (d.findBlock()) {
      any = true;
      while (d.findFilename()) {
        d.readComment();
        d.decompress();
        d.readSegmentEnd();
      }
    }
    if (n && !any) throw std::runtime_error("not a ZPAQ stream");
  });
}

int trit_zpaq_ok(const TritZpaqResult* r) { return r->ok; }
const unsigned char* trit_zpaq_data(const TritZpaqResult* r) {
  return reinterpret_cast<const unsigned char*>(r->data.data());
}
size_t trit_zpaq_len(const TritZpaqResult* r) { return r->data.size(); }
const char* trit_zpaq_error(const TritZpaqResult* r) { return r->error.c_str(); }
void trit_zpaq_free(TritZpaqResult* r) { delete r; }

}  // extern "C"
