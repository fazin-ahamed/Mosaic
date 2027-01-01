#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
name=Qwen4-35B-A3B-MSC-Unified
case ${1:-serve} in
 download) exec python3 windows.py download ;;
 verify) exec sha256sum -c SHA256SUMS ;;
 plan|serve|build) ;;
 *) echo 'Use plan, download, verify, build or serve';exit 2;;
esac
if [[ ${MOSAIC_LEAN:-0} == 1 ]]; then
 export MSC_DEMAND=1 REPACK=0 DRAFT=${DRAFT:-0}
fi
refresh_plan() {
    plan=$(python3 runtime/plan.py)
    read -r device arch free ctx draft reserve port ngl ub actual profile <<< "$plan"
    if [[ ${MOSAIC_WINDOW:-0} == 1 ]]; then
        [[ -z ${NGL:-} ]] || { echo 'Window uses automatic fit. Unset NGL.' >&2; exit 2; }
        reserve=$((reserve+actual-free))
        case ${MOSAIC_PROMPT_MAX:-512} in 256|512|1024) ;; *) echo 'MOSAIC_PROMPT_MAX must be 256, 512 or 1024.' >&2; exit 2;; esac
        MSC_GROUP=${MOSAIC_PROMPT_MAX:-512} MSC_BANK=384
        if ((free<9216));then MSC_GROUP=256 MSC_BANK=256;fi
        if [[ ${MOSAIC_DESKTOP:-0} == 1 ]];then MSC_GROUP=128 MSC_BANK=256;fi
        if ((free<6144 || arch<75));then MSC_GROUP=32 MSC_BANK=96;fi
        if ((MSC_GROUP>512));then reserve=$((reserve+512));fi
        echo "Window | auto fit | $MSC_BANK MiB expert budget | group <= $MSC_GROUP | reserve $reserve MiB | ctx $ctx | KV $profile | MTP $draft"
        return
    fi
    echo "MSC Unified | sm_$arch | free $actual MiB | budget $free MiB | reserve $reserve MiB | ctx $ctx | KV $profile | NGL $ngl | MTP $draft"
}
refresh_plan
[[ ${1:-serve} != plan ]] || exit 0
build="build-sm$arch"
if [[ ${MOSAIC_DESKTOP:-0} == 1 ]]; then build+="-desktop"; fi
key=$(sha256sum runtime/*.py runtime/*.h run.sh | sha256sum | cut -d' ' -f1)
if [[ ! -x "$build/bin/llama-server" || ! -f "$build/.ready" || $(cat "$build/.ready") != "$key" ]];then
 for tool in curl tar cmake nvcc g++; do command -v "$tool" >/dev/null || { echo "Missing $tool";exit 1; };done
 if ! nvcc --list-gpu-code | grep -qx "sm_$arch";then
   echo "nvcc lacks sm_$arch. For GTX 1060 use CUDA Toolkit 12.8 with a compatible GCC.";exit 1
 fi
 mkdir -p "$build/src"
 if [[ ! -f llama.tgz ]];then
   curl -fSL --retry 2 https://codeload.github.com/ggml-org/llama.cpp/tar.gz/d317870 -o llama.tmp
   mv llama.tmp llama.tgz
 fi
 echo '3bcddf4886b1ab89629fc4a1af6c57a9d00234d7a34675c689183155d607df4b  llama.tgz' | sha256sum -c -
 tar xzf llama.tgz --strip-components=1 -C "$build/src"
 for f in install row_reader server_effort demand tier_kv pool_rows window;do python3 "runtime/$f.py" "$build/src";done
 python3 runtime/index_packet.py "$build/src" cuda
 cmake -S "$build/src" -B "$build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$arch" -DLLAMA_BUILD_TESTS=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_USE_PREBUILT_UI=OFF
 cmake --build "$build" --target llama-server -j "${JOBS:-2}"
 echo "$key" > "$build/.ready"
fi
[[ ${1:-serve} != build ]] || exit 0
model=${MODEL:-"$name-00001-of-00002.gguf"}
if [[ ! -f "$model" && -z ${MODEL:-} && -f Qwen4-35B-A3B-RTX3060-MSC-00001-of-00002.gguf ]]; then
 model=Qwen4-35B-A3B-RTX3060-MSC-00001-of-00002.gguf
fi
second=${model%00001-of-00002.gguf}00002-of-00002.gguf
if [[ $model != *00001-of-00002.gguf || ! -f "$model" || ! -f "$second" ]];then
 echo 'Both shards required. Run bash run.sh download or set MODEL to the existing first RTX shard.';exit 1
fi
if [[ $(stat -c%s "$model") != 11687780448 || $(stat -c%s "$second") != 21760487616 ]];then
 echo 'Unexpected shard size. Use the Unified or original RTX3060 MSC checkpoint.';exit 1
fi
# Free memory may change during a long compilation.
refresh_plan
export CUDA_VISIBLE_DEVICES=$device MOSAIC_PLE=read
if ((free < 6144 || arch < 75));then export MSC_DEMAND=1;fi
args=()
batch=256
placement=(-ngl "$ngl" --fit off)
prefix=()
if [[ ${MOSAIC_DESKTOP:-0} == 1 ]]; then
 export MSC_DEMAND=1 MSC_SERIAL=1
 unset QWEN4_MTP_IDS QWEN4_MTP_VOCAB
 prefix=(nice -n 5)
 batch=128
 THREADS=2
 REPACK=0
 args+=(--poll 0 --poll-batch 0 -tb 2 --sleep-idle-seconds 120)
fi
unset MOSAIC_KV
cache=q8_0
if [[ $profile != q8 ]];then
 export MOSAIC_KV=$profile
 cache=q4_0
fi
# Avoid a second CPU weight representation on long, low-memory sessions.
if ((ctx >= 65536)) || [[ ${MOSAIC_DESKTOP:-0} == 1 ]];then args+=(--no-context-shift);fi
default_repack=1
if ((ctx >= 65536 && (free < 6144 || arch < 75)));then default_repack=0;fi
if [[ ${REPACK:-$default_repack} == 0 ]];then
 args+=(--no-repack)
fi
if ((draft));then
 case ${MOSAIC_DRAFT_DEPTH:-2} in 1|2|3) ;; *) echo 'Use MOSAIC_DRAFT_DEPTH=1, 2 or 3' >&2;exit 2;; esac
 unset QWEN4_MTP_IDS
 export QWEN4_MTP_VOCAB=65536
 args+=(--spec-type draft-mtp --spec-draft-n-max "${MOSAIC_DRAFT_DEPTH:-2}" --spec-draft-p-min 0 -ctkd q8_0 -ctvd q8_0)
fi
if [[ ${MOSAIC_WINDOW:-0} == 1 ]];then
 export MOSAIC_WIDE_MOE=1 MOSAIC_INDEX_PACKET=1 MSC_DEMAND=1
 if [[ ${MOSAIC_DESKTOP:-0} != 1 ]];then
   prefix=(nice -n 5)
   args+=(--poll 0 --poll-batch 0)
 fi
 batch=512
 ub=$MSC_GROUP
 if ((ub>batch));then batch=$ub;fi
 placement=(--fit on --fit-ctx "$ctx" --fit-target "$reserve" --moe-cache-mib "$MSC_BANK" --moe-cache-cpu-share 0)
elif ((free < 6144 || arch < 75)) && [[ ${MOSAIC_DESKTOP:-0} != 1 ]]; then prefix=(python3 runtime/plan.py --serve);fi
exec "${prefix[@]}" "$build/bin/llama-server" -m "$model" --alias "$name" --host 127.0.0.1 --port "$port" --jinja "${placement[@]}" --load-mode mmap --lazy-mode on -np 1 -c "$ctx" -b "$batch" -ub "$ub" -t "${THREADS:-4}" -fa on -ctk "$cache" -ctv "$cache" --timeout 86400 --cache-ram 0 --ctx-checkpoints 0 --no-warmup "${args[@]}"
