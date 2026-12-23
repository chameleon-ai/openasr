#!/usr/bin/env bash
# Emit only positive skip decisions. Compare the whole merge with its first
# parent; a rename out of a sensitive path must still show up as a deletion.
set -euo pipefail
[[ $(git rev-parse HEAD^1) == "$BASE" && $(git rev-parse HEAD^2) == "$HEAD_SHA" ]] || exit 0

only() {
  local result=0
  git diff --quiet --no-renames --ignore-submodules=none "$BASE" HEAD -- . "$@" || result=$?
  # A difference is normal; a Git error invalidates the complete selection.
  if (( result > 1 )); then exit "$result"; fi
  return "$result"
}

delivery=(':(exclude,glob)*.md' ':(exclude,glob)docs/**/*.md'
  ':(exclude).github/workflows/deploy-catalog.yml'
  ':(exclude).github/workflows/release-core.yml'
  ':(exclude)scripts/deploy-catalog-edgeone.sh'
  ':(exclude)scripts/finalize-core-release.sh')
cli=(':(exclude,glob)crates/openasr-cli/src/**/*.rs' ':(exclude,glob)skills/openasr/**/*.md')
release_py=':(exclude,glob)tooling/release-manifest/*.py'

# Preserve the existing Linux workspace and parity gates.
if only "${delivery[@]}" "$release_py"; then
  echo delivery_only=true
  echo no_core=true
elif only "${delivery[@]}" "$release_py" "${cli[@]}"; then
  echo no_core=true
fi

# Only exclude known independent inputs. In particular, the Windows ABI
# probe imports release-manifest modules, so do not exclude all Python there.
tools=("${delivery[@]}"
  ':(exclude)tooling/release-manifest/README.md'
  ':(exclude,glob)tooling/modelbench/*.py' ':(exclude,glob)tooling/modelbench/*.md'
  ':(exclude,glob)tooling/publish-model/cards/*.toml'
  ':(exclude,glob)tooling/publish-model/template/*.md.tmpl'
  ':(exclude)tooling/publish-model/scripts/render_card.py'
  ':(exclude)tooling/publish-model/scripts/render_card_test.py'
  ':(exclude,glob)tooling/family-regression/goldens/**/*.txt'
  ':(exclude)tooling/release-manifest/catalog_replicas_test.py'
  ':(exclude)tooling/release-manifest/core_release_finalization_contract_test.py'
  ':(exclude)tooling/release-manifest/model_addition.py'
  ':(exclude)tooling/release-manifest/model_addition_test.py'
  ':(exclude)tooling/desktop-build/rehearse.py'
  ':(exclude).github/workflows/desktop-rehearsal.yml'
  ':(exclude).github/workflows/family-regression.yml'
  ':(exclude).github/workflows/add-capability-pack.yml'
  ':(exclude).github/workflows/deploy-weights.yml'
  ':(exclude)cloudflare/weights/')
if only "${tools[@]}"; then
  echo skip_windows=true
fi
# The macOS/iOS jobs (skip_ios/skip_audio) were removed from ci.yml after
# macOS arm64 runner capacity starvation; restore their selector blocks
# here if those jobs return.
