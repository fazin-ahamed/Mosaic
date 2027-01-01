#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
repo=fazinahamed/Qwen4-35B-A3B-M4-Air-MSC
rev=9632dc33d32d07e90092086b2d74e38bcc251474
first=Qwen4-35B-A3B-M4-Air-MSC-00001-of-00002.gguf
second=${first/00001/00002}
shared="$PWD/Qwen4-35B-A3B-MSC-Unified-00002-of-00002.gguf"
case ${1:-plan} in
    plan) echo 'M4 Air · Metal IQ1_M · 10.83 GB core + 21.76 GB Q8 lookup (reuses verified Unified second shard) · 8K default';;
    download)
        hf download "$repo" --revision "$rev" --exclude '*.gguf' --local-dir air-msc
        if [[ -f "$shared" && ! -e air-msc/$second && ! -L air-msc/$second ]]; then
            echo "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e  $shared" | shasum -a 256 -c -
            ln -s "$shared" "air-msc/$second"
        fi
        if [[ ! -e air-msc/$second ]]; then
            hf download "$repo" "$second" --revision "$rev" --local-dir air-msc
        fi
        hf download "$repo" "$first" --revision "$rev" --local-dir air-msc
        bash air-msc/run.sh verify ;;
    vision)
        [[ -f air-msc/run.sh ]] || { echo 'Run bash mosaic.sh air download first'; exit 1; }
        proj=mmproj-Qwen4-35B-A3B-Q8_0.gguf
        hf download ggml-org/Qwen4-35B-A3B-GGUF "$proj" --revision 3491e7cd686ae33d406931faf76db98fc6cb9c06 --local-dir air-msc
        echo "a9a7a9f782a7865bf7df063814d0c7914d4c726979c397f9bcad7bd8a79cc491  air-msc/$proj" | shasum -a 256 -c -
        export LLAMA_ARG_MMPROJ="$PWD/air-msc/$proj" CTX=69632 DRAFT=0
        exec bash air-msc/run.sh serve ;;
    serve|doctor|verify)
        [[ -f air-msc/run.sh ]] || { echo 'Run bash mosaic.sh air download first';exit 1; }
        export CTX=${CTX:-8192}
        exec bash air-msc/run.sh "$1" ;;
    *) exit 2 ;;
esac
