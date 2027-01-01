#!/usr/bin/env bash
# Build the tuned path separately so the standard Unified install stays usable.
set -euo pipefail
cd "$(dirname "$0")/.."
dest=build-multicast
[[ ! -e "$dest" ]] || { echo "Use a fresh directory or move $dest aside first." >&2; exit 1; }
first=${MODEL:-"$PWD/Qwen4-35B-A3B-MSC-Unified-00001-of-00002.gguf"}
second=${first%00001-of-00002.gguf}00002-of-00002.gguf
[[ $first == *00001-of-00002.gguf && -r $first && -r $second ]] || { echo 'Missing MSC shards. Set MODEL to the first split.' >&2; exit 1; }
[[ $(stat -Lc %s "$first") == 11687780448 && $(stat -Lc %s "$second") == 21760487616 ]] || exit 1
mkdir "$dest"
cd "$dest"
hf download fazinahamed/Qwen4-35B-A3B-RTX3060-MSC --revision 5583fa2d4ff126d0944d98295ceccca21f2bedd4 --include 'runtime/*' --local-dir .
curl -fsSL --retry 2 https://codeload.github.com/ggml-org/llama.cpp/tar.gz/d317870 -o llama.tgz
echo '3bcddf4886b1ab89629fc4a1af6c57a9d00234d7a34675c689183155d607df4b  llama.tgz' | sha256sum -c -
mkdir llama
tar xzf llama.tgz --strip-components=1 -C llama
cp ../runtime/row-reader.h ../runtime/pool_rows.py runtime/
for patch in install policy tier_kv row_reader mapped reserve pool_rows packed_pool pool_cuda sparse_rows isolate shared iqselectors halfwarp hot hot_prefill; do
    extra=()
    if [[ $patch == iqselectors ]]; then extra=(--install); fi
    python3 "runtime/$patch.py" llama "${extra[@]}"
done
python3 ../runtime/server_effort.py llama
python3 ../runtime/index_packet.py llama cuda
python3 ../runtime/window.py llama ring
python3 ../multicast/patch.py llama
python3 ../multicast/packed_index.py llama
if [[ ${MOSAIC_STAGED_HOST:-0} == 1 ]]; then
    patch --batch --forward --fuzz=0 -p1 -d llama < ../multicast/staged-host.patch
fi
if grep -qw avx2 /proc/cpuinfo; then
    echo 'target_compile_options(llama PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-mavx2>)' >> llama/src/CMakeLists.txt
fi
if [[ ${HOST_PAIR:-0} == 1 ]]; then
    for feature in avx2 f16c fma; do
        grep -qw "$feature" /proc/cpuinfo || { echo "Host pair needs $feature" >&2; exit 1; }
    done
    cat >> llama/ggml/src/ggml-cuda/CMakeLists.txt <<'CMAKE'

find_package(OpenMP REQUIRED COMPONENTS CXX)
target_sources(ggml-cuda PRIVATE host_pair.cpp)
target_link_libraries(ggml-cuda PRIVATE OpenMP::OpenMP_CXX)
target_compile_definitions(ggml-cuda PRIVATE MSC_HOST_PAIR=1)
set_source_files_properties(host_pair.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mf16c;-mfma;-fno-fast-math;-ffp-contract=off")
CMAKE
    touch .host-pair
fi
cmake -S llama -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_OPENSSL=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build build -j "${JOBS:-2}" --target llama-server
