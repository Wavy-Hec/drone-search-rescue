#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

usage() {
  cat <<'END'
Download the trained models and the demo video from the GitHub releases and check their checksums.

  scripts/download_assets.sh                   # everything, from the latest release
  scripts/download_assets.sh --list            # only show what there is and where it goes
  scripts/download_assets.sh --only NAME       # one file (can be repeated)
  scripts/download_assets.sh --tag v1.1.0      # from another release

A file that is already there with the right checksum is not downloaded again.
END
}

REPO=Wavy-Hec/drone-search-rescue
# name in the release | where it goes | what it is
ASSETS=(
  "arl-robot-1_policy.pt|downloads/arl-robot-1_policy.pt|flight policy of the drone, for sim/scripts/sar_mission.py"
  "drone_sar_yolo26n.pt|downloads/drone_sar_yolo26n.pt|fine-tuned YOLO26n detector, for gcs/scripts/gcs.py (AGPL-3.0)"
  "rubble_policy.pt|quadruped/checkpoints/rubble_policy.pt|walking policy for the rubble"
  "height_scanner_model_rslrl5.pt|quadruped/checkpoints_2x/height_scanner_model_rslrl5.pt|the first walking policy, converted for Isaac Lab 3.0"
  "height_scanner_model.pt|quadruped/checkpoints_2x/height_scanner_model.pt|the same policy as Isaac Lab 2.x saved it"
  "drone-sar-demo.mp4|downloads/drone-sar-demo.mp4|demo video"
)

TAG="" LIST=0 ONLY=()
while (($#)); do
  case $1 in
    --tag) TAG=${2:?--tag needs a release tag}; shift ;;
    --only) ONLY+=("${2:?--only needs an asset name}"); shift ;;
    --list) LIST=1 ;;
    -h | --help) usage; exit 0 ;;
    *) usage >&2; die "unknown option: $1" 2 ;;
  esac
  shift
done

names=" ${ASSETS[*]%%|*} "
for name in "${ONLY[@]}"; do
  [[ $names == *" $name "* ]] || die "unknown asset: $name (see --list)" 2
done
((${#ONLY[@]})) && names=" ${ONLY[*]} "
selected=()
for asset in "${ASSETS[@]}"; do
  [[ $names == *" ${asset%%|*} "* ]] && selected+=("$asset")
done

if ((LIST)); then
  for asset in "${selected[@]}"; do
    IFS='|' read -r name dest what <<<"$asset"
    printf '%-32s -> %-56s %s\n' "$name" "$dest" "$what"
  done
  exit 0
fi

# fetch NAME FOLDER, with the GitHub CLI if it is logged in
if command -v gh >/dev/null && gh auth status >/dev/null 2>&1; then
  via=gh
  fetch() { gh release download ${TAG:+"$TAG"} --repo "$REPO" --pattern "$1" --dir "$2" --clobber; }
else
  command -v curl >/dev/null || die "neither gh nor curl is available"
  via=curl
  url=https://github.com/$REPO/releases/latest/download
  [[ -n $TAG ]] && url=https://github.com/$REPO/releases/download/$TAG
  fetch() { curl -fsSL --retry 3 -o "$2/$1" "$url/$1"; }
fi
checksum() { sha256sum "$1" | cut -d' ' -f1; }

tmp=$(mktemp -d "${TMPDIR:-/tmp}/dsr-assets.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
echo "release: ${TAG:-latest} of $REPO (via $via)"
fetch SHA256SUMS.txt "$tmp" || die "could not download SHA256SUMS.txt of release ${TAG:-latest}"

for asset in "${selected[@]}"; do
  IFS='|' read -r name dest _ <<<"$asset"
  want=$(awk -v n="$name" '$2 == n || $2 == "*"n {print $1}' "$tmp/SHA256SUMS.txt")
  [[ -n $want ]] || die "$name is not listed in SHA256SUMS.txt"
  if [[ -f $ROOT/$dest && $(checksum "$ROOT/$dest") == "$want" ]]; then
    echo "ok        $dest (already up to date)"
    continue
  fi
  fetch "$name" "$tmp"
  got=$(checksum "$tmp/$name")
  [[ $got == "$want" ]] || die "checksum mismatch for $name: expected $want, got $got"
  mkdir -p "$(dirname "$ROOT/$dest")"
  mv -f "$tmp/$name" "$ROOT/$dest"
  echo "verified  $dest"
done
