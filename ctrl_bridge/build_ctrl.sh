#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
AETHER_BIN="${AETHER_BIN:-aether}"
AETHER_REPO="${AETHER_REPO:-$ROOT/../gh_repo}"
GO_BIN="${GO_BIN:-go}"
BUILD_DIR="$ROOT/ctrl_bridge/_build"

rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR"

# 1. Compile init.ae -> Go source via the Aether compiler
"$AETHER_BIN" emit "$ROOT/init.ae" > "$BUILD_DIR/aura_init_gen.go"

# 2. Copy thin C-ABI export shim (calls init.ae's compiled functions directly)
cp "$ROOT/ctrl_bridge/export.go" "$BUILD_DIR/export.go"

# 3. Wire go.mod to the local Aether runtime
cat << EOF > "$BUILD_DIR/go.mod"
module aura_ctrl

go 1.22

require aether v0.0.0

replace aether => $AETHER_REPO
EOF

# 4. Build native C-ABI shared library libaura_ctrl.so
(cd "$BUILD_DIR" && CGO_ENABLED=1 "$GO_BIN" build -mod=mod -buildmode=c-shared -o "$ROOT/libaura_ctrl.so" .)
echo "Built $ROOT/libaura_ctrl.so directly from $ROOT/init.ae"
