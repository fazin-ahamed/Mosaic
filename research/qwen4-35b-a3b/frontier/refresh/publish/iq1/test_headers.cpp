// Test-only POSIX input for the upstream GGUF parser on machines without macOS.
#include "model/GgufFile.hpp"
#include "model/StepCosts.hpp"
#include <fcntl.h>
#include <unistd.h>
#include <iostream>

namespace splash::model {
struct WeightSource::Impl { std::filesystem::path path; int fd; uint64_t size, offset; };
WeightSource::WeightSource(const std::filesystem::path &path, WeightReads)
    : impl_(std::make_unique<Impl>()) {
  impl_->path = path;
  impl_->size = std::filesystem::file_size(path);
  impl_->fd = open(path.c_str(), O_RDONLY);
  if (impl_->fd < 0) throw std::runtime_error("open failed");
}
WeightSource::~WeightSource() { close(impl_->fd); }
const std::filesystem::path &WeightSource::path() const noexcept { return impl_->path; }
uint64_t WeightSource::bytes() const noexcept { return impl_->size; }
int WeightSource::descriptor() const noexcept { return impl_->fd; }
uint64_t WeightSource::dataOffset() const noexcept { return impl_->offset; }
void WeightSource::setDataOffset(uint64_t off) { impl_->offset = off; }
void readWeightBytes(int fd, uint64_t off, std::span<uint8_t> dst) {
  while (!dst.empty()) {
    auto n = pread(fd, dst.data(), dst.size(), off);
    if (n <= 0) throw std::runtime_error("short read");
    off += n;
    dst = dst.subspan(n);
  }
}
} // namespace splash::model

int main(int argc, char **argv) {
  using namespace splash::model;
  if (argc != 3) return 2;
  OpenGguf gguf({argv[1], argv[2]}, SourceContents::Headers);
  size_t s = 0, m = 0, tables = 0;
  for (const auto &tensor : gguf.file().tensors()) {
    s += tensor.type == 19;
    m += tensor.type == 29;
    tables += tensor.file == 1 && tensor.name == "per_layer_token_embd.weight" &&
              tensor.type == 20 && tensor.bytes == 11520258048ULL;
  }
  if (gguf.file().tensors().size() != 912 || s != 72 || m != 11 || tables != 1) return 3;
  for (uint32_t width = 1; width <= 4; ++width) {
    auto step = StepCosts::forced(width, width, std::nullopt);
    splash::ops::requireStepRows(step);
    if (step.rows != width || step.lanes != width) return 4;
  }
  std::cout << "C++ headers: 912 tensors, IQ1_S=72 IQ1_M=11 IQ4_NL table=1. Serial geometry passed.\n";
}
