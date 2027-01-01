#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
first=${MODEL:-"$PWD/Qwen4-35B-A3B-MSC-Unified-00001-of-00002.gguf"}
second=${first%00001-of-00002.gguf}00002-of-00002.gguf
[[ $first == *00001-of-00002.gguf && -r $first && -r $second ]] || exit 1
bin="$PWD/build-multicast/build/bin"
[[ -x "$bin/llama-server" ]] || { echo 'Run bash multicast/build.sh first.' >&2; exit 1; }
export LD_LIBRARY_PATH="$bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset MOSAIC_HOST_PAIR MOSAIC_LAYER_MAP MOSAIC_BYPASS MOSAIC_ASYNC MOSAIC_PRIORITY MOSAIC_ROLLING MOSAIC_CPU_SLOT MOSAIC_WIDE MOSAIC_HOT MOSAIC_SECOND_COST MOSAIC_KV MOSAIC_HOST_KV MOSAIC_PREFILL QWEN4_MTP_IDS
export MOSAIC_MULTICAST=${MOSAIC_MULTICAST:-0} MOSAIC_MAPPED=17 MOSAIC_PLE=read MOSAIC_SINGLE_ROWS=1 MOSAIC_POOL_RESERVE=128 MOSAIC_POOL_ROWS=1 MOSAIC_PACKED_POOL=all QWEN4_MTP_VOCAB=65536
case $MOSAIC_MULTICAST in 0|1|4) ;; 3|5) export GGML_CUDA_DISABLE_GRAPHS=1 ;; *) echo 'Supported modes are 0, 1, 3, 4 and 5.' >&2; exit 1;; esac
if [[ ${HOST_PAIR:-0} == 1 ]]; then
    [[ -f build-multicast/.host-pair && ${MOSAIC_PATH:-} == ring-priority && $MOSAIC_MULTICAST =~ ^(4|5)$ ]] ||
        { echo 'HOST_PAIR needs a HOST_PAIR=1 build, ring-priority and mode 4 or 5.' >&2; exit 2; }
    export MOSAIC_HOST_PAIR=1 GGML_CUDA_DISABLE_GRAPHS=1
fi
ctx=8192
checkpoints=${MOSAIC_CTX_CHECKPOINTS:-0}
[[ $checkpoints =~ ^[0-3]$ ]] || { echo 'MOSAIC_CTX_CHECKPOINTS must be 0 through 3.' >&2;exit 2; }
case ${MOSAIC_TRIPLES:-0} in
    0) unset MOSAIC_TRIPLES ;;
    1) [[ ${MOSAIC_WINDOW:-0} == 1 ]] || { echo 'Triple reuse requires Window.' >&2; exit 2; }
       export MOSAIC_TRIPLES ;;
    *) echo 'Use MOSAIC_TRIPLES=0 or 1' >&2; exit 2 ;;
esac
case ${MOSAIC_SPILL:-0} in
    0) unset MOSAIC_SPILL ;;
    [1-8]) [[ ${MOSAIC_WINDOW:-0} == 1 && ${MOSAIC_PATH:-} == ring-priority && ${HOST_PAIR:-0} != 1 ]] ||
        { echo 'Extra host layers require Window ring-priority without host pair.' >&2; exit 2; }
        export MOSAIC_SPILL MOSAIC_DOWN_AHEAD=${MOSAIC_DOWN_AHEAD:-2} ;;
    *) echo 'Use MOSAIC_SPILL=0..8' >&2; exit 2 ;;
esac
case ${MOSAIC_RING_EXTRA:-0} in
    0) unset MOSAIC_RING_EXTRA ;;
    [1-8]) [[ ${MOSAIC_WINDOW:-0} == 0 && ${MOSAIC_PATH:-} == ring-priority &&
              ${RING_FIXED:-} == 24x* && ${MOSAIC_DRAFT_DEPTH:-2} == 0 && ${ASYNC_COPY:-0} == 0 &&
              ${MOSAIC_ROOT_BATCH_LOAD:-0} == 1 && ${MOSAIC_ROOT_KEEP:-0} == 1 ]] ||
        { echo 'Extra cached layers need fixed 24-layer serial ring-priority, batched loads, keep, Window off and ASYNC_COPY off.' >&2; exit 2; }
        export MOSAIC_RING_EXTRA ;;
    *) echo 'Use MOSAIC_RING_EXTRA=0..8.' >&2; exit 2 ;;
esac
case ${MOSAIC_DOWN_AHEAD:-0} in
    1|2) [[ ${MOSAIC_WINDOW:-0} == 1 && ${MOSAIC_BULK:-1} == 1 && ${MOSAIC_COALESCE:-1} == 1 ]] ||
       { echo 'Down overlap needs Window with bulk and coalescing enabled.' >&2; exit 2; }
       export MOSAIC_DOWN_AHEAD ;;
    0) unset MOSAIC_DOWN_AHEAD ;;
    *) echo 'Use MOSAIC_DOWN_AHEAD=0, 1 or 2' >&2; exit 2 ;;
esac
case ${MOSAIC_RETAIN:-0} in
    1) [[ ${MOSAIC_WINDOW:-0} == 1 && ${BYPASS_COLD:-0} != 1 && ${ROUTE_PLACEMENT:-2} != 3 ]] ||
       { echo 'Use retention with Window, BYPASS_COLD=0 and placement 0..2.' >&2; exit 2; }
       export MOSAIC_RETAIN=1 ;;
    0) unset MOSAIC_RETAIN ;;
    *) echo 'Use MOSAIC_RETAIN=0 or 1' >&2; exit 2 ;;
esac
if [[ ${MOSAIC_WINDOW:-0} == 1 ]]; then
    case ${MOSAIC_DRAFT_RANGE:-65536} in
        65536|98304|131072) export QWEN4_MTP_VOCAB=${MOSAIC_DRAFT_RANGE:-65536} ;;
        full) unset QWEN4_MTP_VOCAB ;;
        *) echo 'Use MOSAIC_DRAFT_RANGE=65536, 98304, 131072 or full' >&2; exit 2 ;;
    esac
    case ${MOSAIC_TILE_REUSE:-0} in
        1) export MOSAIC_TILE_REUSE=1 ;;
        0) unset MOSAIC_TILE_REUSE ;;
        *) echo 'Use MOSAIC_TILE_REUSE=0 or 1' >&2; exit 2 ;;
    esac
    export MOSAIC_BULK=${MOSAIC_BULK:-1}
    export MOSAIC_PROMPT_MAX=${MOSAIC_PROMPT_MAX:-512}
    case ${MOSAIC_COALESCE:-1} in
        1) export MOSAIC_COALESCE=1 ;;
        0) unset MOSAIC_COALESCE ;;
        *) echo 'Use MOSAIC_COALESCE=0 or 1' >&2; exit 2 ;;
    esac
    case ${MOSAIC_PROMPT_MAX:-512} in 128|256|512|1024) ;; *) echo 'Use MOSAIC_PROMPT_MAX=128, 256, 512 or 1024' >&2; exit 2;; esac
    case ${MOSAIC_BULK:-1} in 0|1) ;; *) echo 'Use MOSAIC_BULK=0 or 1' >&2; exit 2;; esac
fi
case ${MOSAIC_PATH:-staged} in
    ring32|ring64|ring-auto|ring-priority)
        case $MOSAIC_MULTICAST in 0|4|5) ;; *) echo 'Set MOSAIC_MULTICAST=0, 4 or 5.' >&2; exit 2;; esac
        plan=$(python3 multicast/ring.py "$MOSAIC_PATH")
        read -r ctx MOSAIC_MAPPED MOSAIC_HOT mask <<< "$plan"
        if [[ $mask != - ]]; then export MOSAIC_LAYER_MAP=$mask; fi
        export MOSAIC_MAPPED MOSAIC_KV=edges
        if [[ $MOSAIC_MULTICAST == 0 ]]; then
            unset MOSAIC_HOT
        else
            export MOSAIC_HOT MOSAIC_ROLLING=1 MOSAIC_PACKED_POOL=ring
            if [[ $MOSAIC_PATH == ring-priority ]]; then
                export MOSAIC_PRIORITY=1
                if [[ ${PREFILL_REUSE:-0} == 1 ]]; then export MOSAIC_PREFILL=1; fi
                if [[ ${BYPASS_COLD:-0} == 1 ]]; then export MOSAIC_BYPASS=1; fi
                if [[ ${ASYNC_COPY:-0} == 1 ]]; then export MOSAIC_ASYNC=1; fi
            fi
        fi
        ;;
    staged) ;;
    resident|split|combined|adaptive|resident18|rolling)
        case $MOSAIC_MULTICAST in 4|5) ;; *) echo 'Set MOSAIC_MULTICAST=4 or 5.' >&2; exit 2;; esac
        if [[ $MOSAIC_PATH != split ]]; then export MOSAIC_HOT=12; fi
        case $MOSAIC_PATH in
            split|combined) export MOSAIC_CPU_SLOT=1 GGML_CUDA_DISABLE_GRAPHS=1 ;;
            resident18) export MOSAIC_HOT=18 ;;
            rolling) export MOSAIC_HOT=18 MOSAIC_ROLLING=1 ;;
            adaptive) export MOSAIC_HOT=18 MOSAIC_SECOND_COST=0.25 ;;
        esac ;;
    *) echo 'MOSAIC_PATH must be staged, resident, split, combined, resident18, rolling, ring32, ring64, ring-auto, ring-priority or adaptive.' >&2; exit 2 ;;
esac
extra=()
prefix=()
if [[ ${MOSAIC_LEAN:-0} == 1 ]];then export MSC_DEMAND=1; extra+=(--no-repack);fi
batch_width=128
logical=512
if [[ ${MOSAIC_WINDOW:-0} == 1 ]]; then
    [[ ${MOSAIC_PATH:-} == ring-priority && $MOSAIC_MULTICAST =~ ^(4|5)$ && ${HOST_PAIR:-0} != 1 ]] ||
        { echo 'Window requires ring-priority mode 4 or diagnostic 5 with HOST_PAIR off.' >&2; exit 2; }
    export MOSAIC_PREFILL=1 MOSAIC_WIDE_MOE=1 MOSAIC_INDEX_PACKET=1
    PREFILL_REUSE=1
    batch_width=${MOSAIC_PROMPT_MAX:-512}
    export MOSAIC_POOL_RESERVE=$batch_width
    if [[ ${MOSAIC_BULK:-1} == 1 ]]; then export MOSAIC_BULK=1; else unset MOSAIC_BULK; fi
    if ((batch_width>logical));then logical=$batch_width;fi
    prefix=(nice -n 5)
    extra+=(--poll 0 --poll-batch 0)
fi
if [[ ${PREFILL_REUSE:-0} == 1 ]]; then
    [[ ${MOSAIC_PATH:-} == ring-priority ]] || { echo "PREFILL_REUSE requires ring-priority" >&2; exit 2; }
    extra+=(--no-warmup)
fi
case ${MOSAIC_DRAFT_DEPTH:-2} in
    0) unset QWEN4_MTP_VOCAB ;;
    1|2|3) extra+=(--spec-type draft-mtp --spec-draft-n-max "${MOSAIC_DRAFT_DEPTH:-2}" --spec-draft-p-min 0 -ctkd q4_0 -ctvd q4_0) ;;
    *) echo 'Use MOSAIC_DRAFT_DEPTH=0, 1, 2 or 3' >&2;exit 2 ;;
esac
case ${MOSAIC_ROOT_CACHE:-0} in
    0) ;;
    1) [[ ${MOSAIC_PATH:-} == ring-priority && $MOSAIC_MULTICAST == 4 && ${HOST_PAIR:-0} != 1 ]] ||
        { echo 'Root cache needs ring-priority mode 4 with HOST_PAIR off.' >&2;exit 2; } ;;
    *) echo 'Use MOSAIC_ROOT_CACHE=0 or 1' >&2;exit 2 ;;
esac
case ${MOSAIC_DENSE:-0} in
    0) ;;
    1|check)
        [[ ${MOSAIC_DRAFT_DEPTH:-2} == 0 ]] || { echo 'Dense tiles require MOSAIC_DRAFT_DEPTH=0.' >&2; exit 2; }
        if [[ $MOSAIC_DENSE == check ]]; then export GGML_CUDA_DISABLE_GRAPHS=1; fi ;;
    *) echo 'Use MOSAIC_DENSE=0, 1 or check.' >&2; exit 2 ;;
esac
case ${MOSAIC_QSA:-0} in
    0) unset MOSAIC_QSA ;;
    1) [[ ${MOSAIC_DENSE:-0} != 0 && ${MOSAIC_PACKED_POOL:-} == ring ]] ||
        { echo 'MOSAIC_QSA needs a serial ring and MOSAIC_DENSE=1 or check.' >&2; exit 2; }
       export MOSAIC_QSA ;;
    *) echo 'Use MOSAIC_QSA=0 or 1.' >&2; exit 2 ;;
esac
case ${MOSAIC_Q8_ROWS:-0} in
    0) ;;
    1) [[ ${MOSAIC_DENSE:-0} != 0 ]] || { echo 'Q8 rows require MOSAIC_DENSE=1 or check.' >&2; exit 2; } ;;
    *) echo 'Use MOSAIC_Q8_ROWS=0 or 1.' >&2; exit 2 ;;
esac
case ${MOSAIC_HC_PREP:-0} in
    0) ;;
    1) [[ ${MOSAIC_DENSE:-0} != 0 ]] || { echo 'HC preparation requires MOSAIC_DENSE=1 or check.' >&2; exit 2; } ;;
    *) echo 'Use MOSAIC_HC_PREP=0 or 1.' >&2; exit 2 ;;
esac
case ${MOSAIC_HC_POST:-0} in
    0) ;;
    1) [[ ${MOSAIC_Q8_ROWS:-0} == 1 ]] || { echo 'HC post requires MOSAIC_Q8_ROWS=1.' >&2; exit 2; } ;;
    *) echo 'Use MOSAIC_HC_POST=0 or 1.' >&2; exit 2 ;;
esac
case ${MOSAIC_ROOT_TILE:-0} in
    0|1) ;;
    check) export GGML_CUDA_DISABLE_GRAPHS=1 ;;
    *) echo 'Use MOSAIC_ROOT_TILE=0, 1 or check.' >&2; exit 2 ;;
esac
case ${MOSAIC_ROOT_OVERLAP:-0} in
    0) ;;
    1) [[ ${MOSAIC_ROOT_TILE:-0} != 0 ]] || { echo 'Use MOSAIC_ROOT_TILE=1 or check for overlap.' >&2; exit 2; } ;;
    *) echo 'Use MOSAIC_ROOT_OVERLAP=0 or 1.' >&2; exit 2 ;;
esac
case ${MOSAIC_ROOT_BATCH_LOAD:-0} in
    0) ;;
    1) [[ ${MOSAIC_ROOT_OVERLAP:-0} == 1 ]] ||
           { echo 'Batched loads require MOSAIC_ROOT_OVERLAP=1.' >&2; exit 2; } ;;
    *) echo 'Use MOSAIC_ROOT_BATCH_LOAD=0 or 1.' >&2; exit 2 ;;
esac
case ${MOSAIC_FUSED_PREP:-0} in
    0) ;;
    1) [[ ${MOSAIC_ROOT_TILE:-0} != 0 ]] ||
           { echo 'Fused preparation requires MOSAIC_ROOT_TILE=1 or check.' >&2; exit 2; } ;;
    *) echo 'Use MOSAIC_FUSED_PREP=0 or 1.' >&2; exit 2 ;;
esac
case ${MOSAIC_SHARED_ROWS:-0} in
    0) ;;
    1) [[ ${MOSAIC_ROOT_BATCH_LOAD:-0} == 1 && ${MOSAIC_FUSED_PREP:-0} == 1 &&
          ${MOSAIC_Q8_ROWS:-0} == 1 && ${MOSAIC_ROOT_TILE:-0} == "${MOSAIC_DENSE:-0}" ]] ||
           { echo 'Shared rows require batched loads, fused preparation, Q8 rows and matching tile and dense modes.' >&2; exit 2; } ;;
    *) echo 'Use MOSAIC_SHARED_ROWS=0 or 1.' >&2; exit 2 ;;
esac
case ${MOSAIC_JOINT:-0} in
    0) unset MOSAIC_JOINT ;;
    1|2) [[ ${MOSAIC_SHARED_ROWS:-0} == 1 && ${MOSAIC_ROOT_KEEP:-0} == 1 &&
             ${MOSAIC_PACKED_POOL:-} == ring ]] ||
             { echo 'Joint projections require a serial ring with shared rows and root retention.' >&2; exit 2; }
         export MOSAIC_JOINT ;;
    *) echo 'Use MOSAIC_JOINT=0, 1 or 2.' >&2; exit 2 ;;
esac
case ${MOSAIC_GROUPED:-0} in
    0) unset MOSAIC_GROUPED ;;
    1) [[ ${MOSAIC_DENSE:-0} != 0 && ${MOSAIC_PACKED_POOL:-} == ring ]] ||
           { echo 'Grouped projections require a serial ring and dense tiles.' >&2; exit 2; }
       export MOSAIC_GROUPED ;;
    *) echo 'Use MOSAIC_GROUPED=0 or 1.' >&2; exit 2 ;;
esac
case ${MOSAIC_ROOT_KEEP:-0} in
    0|1) ;;
    *) echo 'Use MOSAIC_ROOT_KEEP=0 or 1.' >&2; exit 2 ;;
esac
if [[ ${MOSAIC_ROOT_TILE:-0} != 0 || ${MOSAIC_ROOT_KEEP:-0} == 1 ]]; then
    [[ ${MOSAIC_ROOT_CACHE:-0} == 1 && ${MOSAIC_DRAFT_DEPTH:-2} == 0 ]] ||
        { echo 'Serial expert options require MOSAIC_ROOT_CACHE=1 and MOSAIC_DRAFT_DEPTH=0.' >&2; exit 2; }
    if [[ ${MOSAIC_ROOT_KEEP:-0} == 1 ]]; then
        [[ $MOSAIC_HOT -ge 16 && $MOSAIC_HOT -le 128 && -z ${MOSAIC_BYPASS:-} && ${MOSAIC_RETAIN:-0} == 0 ]] ||
            { echo 'MOSAIC_ROOT_KEEP needs 16 to 128 slots, no bypass and no retention.' >&2; exit 2; }
    fi
fi
exec "${prefix[@]}" "$bin/llama-server" "${extra[@]}" -m "$first" --alias Qwen4-35B-A3B-MSC-Unified -ngl 99 -fa on -t "${THREADS:-2}" --host 127.0.0.1 --port "${PORT:-8080}" --jinja -np 1 -ub "$batch_width" -b "$logical" -c "$ctx" -bs --cache-ram 0 --ctx-checkpoints "$checkpoints" --fit off --load-mode none -lv 2 -ctk q4_0 -ctv q4_0 -ncmoe 0
