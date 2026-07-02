# Source this on a LOCAL NixOS box before `uv run ...` (NOT needed on the cluster,
# which is glibc). pip/uv wheels dlopen libstdc++/libz/openssl at runtime, and
# torch.compile's inductor shells out to `openssl`; none are on a NixOS default
# path. Resolves them from the Nix store and exports HRM_ATTN=sdpa.
#
#   source scripts/nixos_local_env.sh
#   uv run --extra cpu bash scripts/run_cpu_smoke.sh
_add_lib() { local d; d=$(dirname "$(ls -t /nix/store/*/lib/"$1" 2>/dev/null | head -1)" 2>/dev/null); [ -n "$d" ] && [ -d "$d" ] && export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"; }
export LD_LIBRARY_PATH="$(dirname "$(gcc -print-file-name=libstdc++.so.6)"):${LD_LIBRARY_PATH:-}"
for so in libz.so.1 libffi.so libbz2.so.1 liblzma.so.5 libssl.so libcrypto.so; do _add_lib "$so"; done
# openssl binary on PATH (torch.compile / inductor needs it)
_ossl=$(ls -t /nix/store/*openssl*-bin/bin/openssl 2>/dev/null | head -1)
[ -n "$_ossl" ] && export PATH="$(dirname "$_ossl"):$PATH"
export HRM_ATTN=sdpa
