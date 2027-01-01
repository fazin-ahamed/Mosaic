#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ${1:-} == iq1 ]]; then shift; exec bash iq1/run.sh "$@"; fi
if [[ ${1:-} == math ]]; then shift; exec python3 reasoning/solve.py "$@"; fi
if [[ ${1:-} == context ]]; then shift; exec python3 mlx/relay.py "$@"; fi
profile=${1:-auto}
action=${2:-plan}
[[ $# -le 2 ]] || exit 2
if [[ $profile == combined ]]; then
    case $action in
        plan) echo 'Experimental Apple silicon MLX Q4 chat with shared expert tiles, Metal draft selection and verified suffixes.'; exit 0 ;;
        build) exec bash mosaic.sh mlx build ;;
        benchmark|test) exec bash benchmark-mac.sh combined ;;
        chat)
            export MOSAIC_COMBINED=1 MOSAIC_MLX=duplex MOSAIC_MLX_ROUTE4=1
            export MOSAIC_SLOTS=${BOUNDED_SLOTS:-16} HYPERSTREAM_EXPERIMENT=1
            export MOSAIC_DRAFT_PAGES=metal MOSAIC_DRAFT_TOP=1 MOSAIC_CONTINUATION=1
            [[ $MOSAIC_SLOTS =~ ^([89]|[1-3][0-9]|4[0-8])$ ]] || { echo 'Use BOUNDED_SLOTS=8..48' >&2; exit 2; }
            profile=hyperstream ;;
        *) echo 'Use plan, build, benchmark or chat' >&2; exit 2 ;;
    esac
fi
if [[ $profile == auto ]]; then
    case "$(uname -s)-$(uname -m)" in
        Darwin-arm64) profile=mlx ;;
        Linux-*)
            if command -v nvidia-smi >/dev/null && nvidia-smi -L | grep -q '^GPU '; then profile=cuda
            elif grep -qsx 0x1002 /sys/class/drm/card[0-9]*/device/vendor; then profile=vulkan
            else profile=cpu; fi ;;
        *) echo "Choose Apple Silicon or Linux. See the model card." >&2; exit 2 ;;
    esac
fi
if [[ ${MOSAIC_DESKTOP:-0} == 1 ]]; then
    case $profile in
        small) export CTX=${CTX:-4096} ;;
        mlx|mlx16|cpu|hyperstream)
            export EXPERT_LAYERS=40 MOSAIC_MLX=stock HYPERSTREAM_STOCK=1
            export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
            if [[ $profile == mlx16 ]]; then profile=mlx; fi
            if [[ $action == plan ]]; then echo 'Desktop MLX | 40 streamed layers | no persistent expert bank | 64 MiB allocator cache'; fi ;;
        multicast|air)
            if [[ $action == serve || $action == vision ]]; then
                echo 'Desktop mode requires cuda, small, vulkan, hip, mlx, cpu or hyperstream chat' >&2; exit 2
            fi ;;
    esac
fi
if [[ ${MOSAIC_WINDOW:-0} == 1 ]]; then
    case $profile in
        mlx|mlx16|hyperstream)
            if [[ $profile == mlx16 ]]; then profile=mlx; fi
            export EXPERT_LAYERS=40 MOSAIC_MLX=window
            if [[ $action == plan ]]; then
                echo 'Window | MLX Q4 | private slots plus shared scratch (108/216/432 MiB for 8/16/32 rows) | single stream | experimental'
                exit 0
            fi ;;
        cpu|air) echo 'Window requires Metal MLX, CUDA, Vulkan or HIP.' >&2; exit 2 ;;
    esac
fi
case $profile in
    air) exec bash air.sh "$action" ;;
    vulkan|hip)
        args=(--backend "$profile" --port "${PORT:-8080}")
        if [[ -n ${CTX:-} ]]; then args+=(--ctx "$CTX"); fi
        if [[ ${COMPACT:-0} == 1 ]]; then args+=(--compact); fi
        if [[ ${DRAFT:-0} == 1 ]]; then args+=(--draft); fi
        if [[ ${KV:-} == q8 ]]; then args+=(--q8); fi
        if [[ -n ${NGL:-} ]]; then args+=(--ngl "$NGL"); fi
        exec python3 windows.py "$action" "${args[@]}" ;;
    small|cuda)
        if [[ $profile == small ]]; then export VRAM_LIMIT=4096 DRAFT=0 CTX=${CTX:-8192}; fi
        case $action in
            plan|build|download|verify|serve) exec bash run.sh "$action" ;;
            *) exit 2 ;;
        esac ;;
    hyperstream)
        case $action in
            plan) echo 'HyperStream · stock streamed Q4 text · DFlash2 experimental · use air vision for the separate Metal trial' ;;
            build) exec bash mosaic.sh mlx build ;;
            benchmark|test) exec bash benchmark-mac.sh ;;
            chat)
                [[ $(uname -sm) == "Darwin arm64" ]] || { echo 'Use native Apple silicon' >&2; exit 1; }
                [[ -e mlx/.venv ]] || bash mosaic.sh hyperstream build
                [[ -f mlx/.venv/.mosaic-backend && $(cat mlx/.venv/.mosaic-backend) == mac ]] || { echo 'Build in a fresh folder' >&2; exit 1; }
                if [[ ${MOSAIC_MLX:-} == window || ${MOSAIC_MLX:-} == duplex ]]; then
                    if [[ ${MOSAIC_COMBINED:-0} == 1 ]]; then
                        mlx/.venv/bin/python mlx/test_route_tiles.py --metal >&2
                        mlx/.venv/bin/python mlx/test_draft_pages.py --metal >&2
                    fi
                    xcrun clang -fblocks -O3 -dynamiclib mlx/fill.c -o mlx/fill.dylib
                    exec nice -n 5 mlx/.venv/bin/python mlx/apple.py
                fi
                exec mlx/.venv/bin/python mlx/apple.py ;;
            *) echo 'Use plan, build, chat or benchmark' >&2; exit 2 ;;
        esac ;;
    mlx16)
        export EXPERT_LAYERS=40 MOSAIC_SLOTS=96 MOSAIC_MLX=metal
        if [[ $action == plan ]];then echo 'MLX Q4 · 40 mapped layers · 96 cached experts/layer · ~8.4 GB estimated weights including cache, before overhead';exit 0;fi
        exec bash mosaic.sh mlx "$action" ;;
    mlx|cpu)
        backend=mac
        if [[ $profile == cpu ]]; then backend=cpu; export EXPERT_LAYERS=${EXPERT_LAYERS:-40}; fi
        case $action in
            plan) echo "MLX 4-bit text | backend $backend | streamed layers ${EXPERT_LAYERS:-24} | ~31.3 GB download on first serve" ;;
            build) exec bash mlx/setup.sh "$backend" ;;
            serve)
                [[ -f mlx/.venv/.mosaic-backend && $(cat mlx/.venv/.mosaic-backend) == "$backend" ]] || { echo "Run bash mosaic.sh $profile build first" >&2; exit 1; }
                if [[ $backend == mac && ${MOSAIC_MLX:-} =~ ^(parallel|pipeline|duplex|window)$ ]]; then
                    xcrun clang -fblocks -O3 -dynamiclib mlx/fill.c -o mlx/fill.dylib
                fi
                if [[ ${MOSAIC_MLX:-} == window ]]; then exec nice -n 5 mlx/.venv/bin/python mlx/mlx_rows.py; fi
                exec mlx/.venv/bin/python mlx/mlx_rows.py ;;
            *) exit 2 ;;
        esac ;;
    multicast)
        case $action in
            plan)
                case ${MOSAIC_PATH:-staged} in
                    ring32|ring64|ring-auto|ring-priority) python3 multicast/ring.py "$MOSAIC_PATH" >/dev/null ;;
                    *) echo 'Experimental RTX 3060 | sm_86 | 8192 context | 17 mapped layers | uses Unified GGUF pair' ;;
                esac ;;
            build|serve) exec bash "multicast/$action.sh" ;;
            *) exit 2 ;;
        esac ;;
    *) echo 'Profiles: auto, air, math, hyperstream, mlx16, cuda, small, vulkan, hip, mlx, cpu, multicast' >&2; exit 2 ;;
esac
