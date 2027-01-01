#!/usr/bin/env bash
# Exercise the launcher without weights or a CUDA device.
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/multicast" "$tmp/build-multicast/build/bin"
cp serve.sh "$tmp/multicast/"
cd "$tmp"
touch Qwen4-35B-A3B-MSC-Unified-0000{1,2}-of-00002.gguf
echo 'print("8192 24 80 -")' > multicast/ring.py
cat > build-multicast/build/bin/llama-server <<'EOF'
#!/usr/bin/env bash
echo "cache=${MOSAIC_ROOT_CACHE:-0} slots=${MOSAIC_HOT:-0} vocab=${QWEN4_MTP_VOCAB:-none} dense=${MOSAIC_DENSE:-0} disable_graphs=${GGML_CUDA_DISABLE_GRAPHS:-0} batch=${MOSAIC_ROOT_BATCH_LOAD:-0} ahead=${MOSAIC_PLE_AHEAD:-0} reader=${MOSAIC_PLE_CACHE:-two} hc=${MOSAIC_HC_PREP:-0},${MOSAIC_HC_POST:-0} shared=${MOSAIC_SHARED_ROWS:-0} qsa=${MOSAIC_QSA:-0} joint=${MOSAIC_JOINT:-0} grouped=${MOSAIC_GROUPED:-0} $*"
EOF
chmod +x build-multicast/build/bin/llama-server
launch() { env -i PATH="$PATH" "$@" bash multicast/serve.sh; }
[[ $(launch) == *"--spec-type draft-mtp --spec-draft-n-max 2 "* ]]
args=(MOSAIC_PATH=ring-priority MOSAIC_MULTICAST=4 MOSAIC_ROOT_CACHE=1)
result=$(launch "${args[@]}" MOSAIC_DRAFT_DEPTH=0)
[[ $result == "cache=1 slots=80 vocab=none "* && $result != *--spec* && $result != *-ctkd* && $result != *-ctvd* ]]
for n in 1 2 3; do
    [[ $(launch "${args[@]}" MOSAIC_DRAFT_DEPTH=$n) == *"--spec-draft-n-max $n "* ]]
done
for invalid in MOSAIC_DRAFT_DEPTH=-1 MOSAIC_DRAFT_DEPTH=4 MOSAIC_ROOT_CACHE=1 MOSAIC_ROOT_CACHE=2; do
    if launch "$invalid" 2>/dev/null; then exit 1; fi
done
# Extra serial kernels must never be silently activated on draft launches.
for invalid in MOSAIC_ROOT_TILE=1 MOSAIC_ROOT_TILE=check MOSAIC_ROOT_KEEP=1 MOSAIC_DENSE=1 MOSAIC_DENSE=check; do
    if launch "${args[@]}" "$invalid" 2>/dev/null; then exit 1; fi
done
args+=(MOSAIC_DRAFT_DEPTH=0)
[[ $(launch "${args[@]}") == *"dense=0 disable_graphs=0 "* ]]
[[ $(launch "${args[@]}" MOSAIC_DENSE=1) == *"dense=1 disable_graphs=0 "* ]]
[[ $(launch "${args[@]}" MOSAIC_DENSE=check) == *"dense=check disable_graphs=1 "* ]]
if launch "${args[@]}" MOSAIC_DENSE=2 2>/dev/null; then exit 1; fi
result=$(launch "${args[@]}" MOSAIC_ROOT_TILE=1)
[[ $result == "cache=1 slots=80 vocab=none "* ]]
[[ $(launch "${args[@]}" MOSAIC_ROOT_KEEP=1) == "cache=1 slots=80 vocab=none "* ]]
echo 'print("8192 24 83 -")' > multicast/ring.py
result=$(launch "${args[@]}" MOSAIC_ROOT_TILE=1 MOSAIC_ROOT_KEEP=1 MOSAIC_ROOT_OVERLAP=1 \
    MOSAIC_ROOT_BATCH_LOAD=1 MOSAIC_DENSE=1 MOSAIC_PLE_AHEAD=1 MOSAIC_PLE_CACHE=segmented8)
[[ $result == "cache=1 slots=83 vocab=none dense=1 disable_graphs=0 batch=1 ahead=1 reader=segmented8 "* ]]
echo 'print("8192 24 129 -")' > multicast/ring.py
if launch "${args[@]}" MOSAIC_ROOT_KEEP=1 2>/dev/null; then exit 1; fi
echo 'print("8192 21 40 -")' > multicast/ring.py
result=$(launch "${args[@]}" MOSAIC_ROOT_TILE=check MOSAIC_ROOT_KEEP=1 MOSAIC_ROOT_OVERLAP=1 MOSAIC_ROOT_BATCH_LOAD=1)
[[ $result == "cache=1 slots=40 vocab=none "* ]]
for invalid in MOSAIC_ROOT_TILE=2 MOSAIC_ROOT_KEEP=2 MOSAIC_ROOT_OVERLAP=1 MOSAIC_ROOT_OVERLAP=2 MOSAIC_ROOT_BATCH_LOAD=1 MOSAIC_ROOT_BATCH_LOAD=2; do
    if launch "${args[@]}" "$invalid" 2>/dev/null; then exit 1; fi
done
if launch "${args[@]}" MOSAIC_FUSED_PREP=1 2>/dev/null; then exit 1; fi
if launch "${args[@]}" MOSAIC_ROOT_TILE=1 MOSAIC_FUSED_PREP=2 2>/dev/null; then exit 1; fi
[[ $(launch "${args[@]}" MOSAIC_ROOT_TILE=check MOSAIC_FUSED_PREP=1) == *"disable_graphs=1 "* ]]
if launch "${args[@]}" MOSAIC_Q8_ROWS=1 2>/dev/null; then exit 1; fi
if launch "${args[@]}" MOSAIC_DENSE=1 MOSAIC_Q8_ROWS=2 2>/dev/null; then exit 1; fi
[[ $(launch "${args[@]}" MOSAIC_DENSE=check MOSAIC_Q8_ROWS=1) == *"disable_graphs=1 "* ]]
if launch "${args[@]}" MOSAIC_HC_PREP=1 2>/dev/null; then exit 1; fi
if launch "${args[@]}" MOSAIC_DENSE=1 MOSAIC_HC_PREP=2 2>/dev/null; then exit 1; fi
[[ $(launch "${args[@]}" MOSAIC_DENSE=check MOSAIC_HC_PREP=1) == *"disable_graphs=1 "* ]]
if launch "${args[@]}" MOSAIC_DENSE=1 MOSAIC_HC_POST=1 2>/dev/null; then exit 1; fi
if launch "${args[@]}" MOSAIC_DENSE=1 MOSAIC_Q8_ROWS=1 MOSAIC_HC_POST=2 2>/dev/null; then exit 1; fi
[[ $(launch "${args[@]}" MOSAIC_DENSE=check MOSAIC_Q8_ROWS=1 MOSAIC_HC_POST=1) == *"disable_graphs=1 "* ]]
[[ $(launch "${args[@]}" MOSAIC_DENSE=1 MOSAIC_Q8_ROWS=1) == *"hc=0,0 "* ]]
[[ $(launch "${args[@]}" MOSAIC_DENSE=1 MOSAIC_Q8_ROWS=1 MOSAIC_HC_PREP=1 MOSAIC_HC_POST=1) == *"hc=1,1 "* ]]
if launch "${args[@]}" MOSAIC_SHARED_ROWS=1 2>/dev/null; then exit 1; fi
joint=(MOSAIC_ROOT_BATCH_LOAD=1 MOSAIC_ROOT_OVERLAP=1 MOSAIC_FUSED_PREP=1 MOSAIC_Q8_ROWS=1)
extended=("${args[@]}" "${joint[@]}" MOSAIC_ROOT_KEEP=1 MOSAIC_ROOT_TILE=1 MOSAIC_DENSE=1 RING_FIXED=24x40 MOSAIC_RING_EXTRA=6)
[[ $(launch "${extended[@]}") == *"batch=1 "* ]]
[[ $(launch "${extended[@]}") == *"qsa=0 "* ]]
[[ $(launch "${extended[@]}") == *"joint=0 grouped=0 "* ]]
for mode in 1 2; do
    [[ $(launch "${extended[@]}" MOSAIC_SHARED_ROWS=1 MOSAIC_JOINT="$mode" MOSAIC_GROUPED=1) == *"joint=$mode grouped=1 "* ]]
done
for invalid in MOSAIC_JOINT=1 MOSAIC_JOINT=3 MOSAIC_GROUPED=2; do
    if launch "${extended[@]}" "$invalid" 2>/dev/null; then exit 1; fi
done
if launch "${args[@]}" MOSAIC_GROUPED=1 2>/dev/null; then exit 1; fi
[[ $(launch "${extended[@]}" MOSAIC_QSA=1) == *"qsa=1 "* ]]
if launch "${extended[@]}" MOSAIC_QSA=2 2>/dev/null; then exit 1; fi
if launch "${args[@]}" MOSAIC_QSA=1 2>/dev/null; then exit 1; fi
if launch MOSAIC_DRAFT_DEPTH=0 MOSAIC_DENSE=1 MOSAIC_QSA=1 2>/dev/null; then exit 1; fi
for invalid in MOSAIC_RING_EXTRA=9 MOSAIC_RING_EXTRA=-1 MOSAIC_ROOT_KEEP=0 MOSAIC_ROOT_BATCH_LOAD=0 ASYNC_COPY=1 RING_FIXED=23x40 MOSAIC_WINDOW=1 MOSAIC_DRAFT_DEPTH=1; do
    if launch "${extended[@]}" "$invalid" 2>/dev/null; then exit 1; fi
done
for m in 1 check; do
    [[ $(launch "${args[@]}" "${joint[@]}" MOSAIC_ROOT_TILE="$m" MOSAIC_DENSE="$m" MOSAIC_SHARED_ROWS=1) == *"shared=1 "* ]]
done
if launch "${args[@]}" "${joint[@]}" MOSAIC_ROOT_TILE=check MOSAIC_DENSE=1 MOSAIC_SHARED_ROWS=1 2>/dev/null; then exit 1; fi
