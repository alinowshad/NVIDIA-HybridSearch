#!/usr/bin/env bash
set -euo pipefail
build_dir="${1:-build}"
cmake -S . -B "$build_dir" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-86}"
cmake --build "$build_dir" --target search_b_corrected build_cagra_index -j "${BUILD_JOBS:-4}"
cat > "$build_dir/search_build_manifest.json" <<'EOF'
{"status": "BUILT", "stage": "search", "standalone": true}
EOF
