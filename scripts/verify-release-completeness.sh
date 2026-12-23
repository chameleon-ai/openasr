#!/usr/bin/env bash
# Verify a GitHub Release (draft or public) has the required subject set.
# Draft releases are invisible to contents:read tokens; callers must supply
# a token that can see the release.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_ROOT"

# A reference is scoped to the GPU set only. Never report whole-release
# completeness, issue new signatures, or overwrite an existing catalog here.
if [[ "${1:-}" == "--backend-reference" ]]; then
  shift
  unset OPENASR_CATALOG_SIGNING_KEY_SEED_HEX signing_key_seed
  exec python3 tooling/release-manifest/backend_reference.py verify "$@"
fi

[ "$#" -ge 1 ] && [ "$#" -le 2 ] || {
  echo "usage: $(basename "$0") vX.Y.Z [owner/repo]" >&2
  exit 1
}
tag="$1"
[[ "$tag" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || {
  echo "tag must be vX.Y.Z" >&2
  exit 1
}
version="${tag#v}"
repository="${2:-${GITHUB_REPOSITORY:-chameleon-ai/openasr}}"
command -v gh >/dev/null 2>&1 || { echo "gh is required" >&2; exit 1; }
command -v python3 >/dev/null 2>&1 || { echo "python3 is required" >&2; exit 1; }

backend_version="$(python3 tooling/release-manifest/hosted_backend.py source "$tag")"
if [ "$backend_version" != "$version" ]; then
  [ "$repository" = "QuintinShaw/openasr" ] || exit 1
  python3 tooling/release-manifest/hosted_backend.py verify "$tag"
  # Check the complete original release, including detached signatures.
  version="$backend_version"
  tag="v$version"
  REQUIRE_QUALIFICATION_SIGNATURES=true
fi

pack_dir="$(mktemp -d)"
actual_file="$(mktemp)"
cleanup() { rm -rf -- "$pack_dir" "$actual_file"; }
trap cleanup EXIT

gh release view "$tag" --repo "$repository" --json assets \
  --jq '.assets[].name' | sort > "$actual_file"
# A release carries all 21 Windows backend packs or none (skip-windows).
# From Core 0.2.3 those descriptions travel inside the attested candidate
# catalog, so a full release has no backend-pack assets either; the Windows
# neutral host archive distinguishes it from a genuinely Windows-free draft.
if grep -q '^backend-pack-.*\.json$' "$actual_file" || \
   grep -q 'windows-x86_64-neutral\.zip$' "$actual_file"; then
  pack_args=()
else
  pack_args=(--skip-windows)
fi
if grep -q '^backend-pack-.*\.json$' "$actual_file"; then
  python3 tooling/release-manifest/gh_release.py download-packs "$tag" "$pack_dir" --repo "$repository" "${pack_args[@]}"
fi
# A skip-apple release carries no xcframework SDK artifact. The xcframework is
# required exactly when the matrix has Apple legs, so derive that from the
# release's own asset list; a full release is still held to every Apple subject.
apple_args=()
if ! grep -q "^openasr-${version}-xcframework\.zip$" "$actual_file"; then
  apple_args=(--skip-apple)
fi
python3 tooling/release-manifest/release_completeness.py compare \
  --version "$version" \
  --pack-dir "$pack_dir" \
  --actual-file "$actual_file" \
  "${pack_args[@]}" "${apple_args[@]}"

# A Windows-free release emits no qualification metadata at all, so there is
# nothing to download or unpack. This also keeps legacy releases that publish
# individual manifests (pre-index) on their existing path. A release with
# backend entries is still held to the index by the compare step above (it
# fails there if it is missing).
if grep -q -- '-qualification-.*\.json$' "$actual_file"; then
  qualification_args=()
  if [ "${REQUIRE_QUALIFICATION_SIGNATURES:-false}" = true ] || grep -q -- '-qualification-index.signature.json$' "$actual_file"; then
    qualification_args+=(--signed)
  fi
  python3 tooling/release-manifest/gh_release.py download-qualifications "$tag" "$pack_dir" \
    --repo "$repository" "${qualification_args[@]}"
fi
