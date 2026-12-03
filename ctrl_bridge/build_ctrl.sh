#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AETHER_BIN="${AETHER_BIN:-$(command -v aether || echo "${ROOT_DIR}/../tmp_go/aether")}"
AETHER_REPO="${AETHER_REPO:-${ROOT_DIR}/../gh_repo}"
GO_BIN="${GO_BIN:-$(command -v go || echo "/home/spark/go-sdk/go/bin/go")}"

rm -rf "${ROOT_DIR}/ctrl_bridge/_build"
mkdir -p "${ROOT_DIR}/ctrl_bridge/_build"
"${AETHER_BIN}" emit "${ROOT_DIR}/init.ae" > "${ROOT_DIR}/ctrl_bridge/_build/aura_init_gen.go"
cp "${ROOT_DIR}/ctrl_bridge/export.go" "${ROOT_DIR}/ctrl_bridge/_build/export.go"
cat <<GOMOD > "${ROOT_DIR}/ctrl_bridge/_build/go.mod"
module aura_ctrl

go 1.22

require aether v0.0.0

replace aether => ${AETHER_REPO}
GOMOD
(cd "${ROOT_DIR}/ctrl_bridge/_build" && CGO_ENABLED=1 "${GO_BIN}" build -mod=mod -buildmode=c-shared -o "${ROOT_DIR}/libaura_ctrl.so" .)
rm -rf "${ROOT_DIR}/ctrl_bridge/_build"
echo "Built libaura_ctrl.so successfully."
