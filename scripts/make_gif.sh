#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

usage() {
  cat <<'END'
Make a GIF from a video with ffmpeg, or an animated WebP if the name of the output ends in .webp. For the simulator's
films WebP is sharper and less than half as big. For the map, which is mostly flat colours, a GIF is fine.

  scripts/make_gif.sh sim/runs/demo/mission.mp4 flight.webp --start 55 --duration 18 --speed 1.8 --fps 18 --width 960
  scripts/make_gif.sh sim/runs/walk/rescue.mp4 finale.webp --duration 21 --width 880 --quality 35
  scripts/make_gif.sh gcs/runs/demo/dashboard.mp4 map.gif --dashboard --speed 24 --hold 1

  --start S, --duration S    the part of the video in seconds (default: all of it)
  --crop W:H:X:Y             the part of the picture, before scaling
  --width W                  width of the GIF (default 800)
  --fps F                    frames per second (default 15, never more than the video has)
  --speed X                  2 plays twice as fast (default 1)
  --hold S                   how much longer the last picture stays, up to 650 (default 0)
  --dashboard                for the ground station's window: one palette for all frames, and each frame stores only
                             what changed. Without it, for moving cameras, every frame has its own palette.
  --colors N                 size of the palette, 2 to 256 (default 96, with --dashboard 256)
  --dither NAME              bayer0 (strongest) to bayer5, bayer (= bayer3), sierra or none
                             (default bayer, with --dashboard none)
  --no-denoise               do not smooth the video's compression noise, which makes GIFs bigger
  --quality Q                for .webp only, 0 to 100 (default 42). The palette's options do nothing there
END
}

[[ ${1:-} == -h || ${1:-} == --help ]] && { usage; exit 0; }
(($# >= 2)) || { usage >&2; exit 2; }
IN=$1 OUT=$2
shift 2
START=0 DURATION="" CROP="" WIDTH=800 FPS=15 SPEED=1 COLORS="" DITHER="" DENOISE=1 DASHBOARD=0 HOLD=0 QUALITY=42
while (($#)); do
  case $1 in
    --start) START=${2:?--start needs seconds}; shift ;;
    --duration) DURATION=${2:?--duration needs seconds}; shift ;;
    --crop) CROP=${2:?--crop needs W:H:X:Y}; shift ;;
    --width) WIDTH=${2:?--width needs pixels}; shift ;;
    --fps) FPS=${2:?--fps needs a frame rate}; shift ;;
    --speed) SPEED=${2:?--speed needs a factor}; shift ;;
    --colors) COLORS=${2:?--colors needs a number}; shift ;;
    --dither) DITHER=${2:?--dither needs bayer, bayer0-5, sierra or none}; shift ;;
    --no-denoise) DENOISE=0 ;;
    --quality) QUALITY=${2:?--quality needs a number}; shift ;;
    --dashboard) DASHBOARD=1 ;;
    --hold) HOLD=${2:?--hold needs seconds}; shift ;;
    -h | --help) usage; exit 0 ;;
    *) usage >&2; die "unknown option: $1" 2 ;;
  esac
  shift
done
[[ -f $IN ]] || die "no such video: $IN"
command -v ffmpeg >/dev/null && command -v ffprobe >/dev/null || die "ffmpeg and ffprobe are needed"

if ((DASHBOARD)); then
  denoise="hqdn3d=0:0:6:6" # over time only, which keeps the text sharp
  COLORS=${COLORS:-256} DITHER=${DITHER:-none}
  palettegen="stats_mode=full:max_colors=$COLORS"
  paletteuse="diff_mode=rectangle"
else
  denoise="hqdn3d=4:3:6:4.5,gblur=sigma=0.5"
  COLORS=${COLORS:-96} DITHER=${DITHER:-bayer}
  palettegen="stats_mode=single:max_colors=$COLORS"
  paletteuse="new=1"
fi
((COLORS >= 2 && COLORS <= 256)) || die "--colors must be 2 to 256" 2
# 10#0 in front: 08 is not octal, and .5 has no digits before the point
[[ $HOLD =~ ^([0-9]+[.]?[0-9]*|[.][0-9]+)$ ]] && ((10#0${HOLD%.*} <= 650)) || die "--hold must be 0 to 650 seconds" 2
case $DITHER in
  bayer) paletteuse+=":dither=bayer:bayer_scale=3" ;;
  bayer[0-5]) paletteuse+=":dither=bayer:bayer_scale=${DITHER#bayer}" ;;
  sierra) paletteuse+=":dither=sierra2_4a" ;;
  none) paletteuse+=":dither=none" ;;
  *) die "--dither must be bayer, bayer0-5, sierra or none" 2 ;;
esac

# prints one field of the first video stream
probe() { ffprobe -v error -select_streams v:0 -show_entries "stream=$1" -of csv=s=x:p=0 "${@:2}"; }

# The GIF shows at most the frames the video has. The last one stays for its own time plus the hold, in 1/100 s;
# -1 leaves it to ffmpeg.
video_fps=$(probe r_frame_rate "$IN")
timing=$(python3 - "$FPS" "$video_fps" "$SPEED" "$HOLD" <<'END'
import sys
from fractions import Fraction

wanted, video, speed = map(Fraction, sys.argv[1:4])
hold = float(sys.argv[4])
fps = float(min(wanted, video * speed))
print(fps, round(100 / fps + 100 * hold) if hold > 0 else -1)
END
)
read -r FPS final_delay <<<"$timing"

filters=""
[[ -n $CROP ]] && filters+="crop=$CROP:exact=1," # exact: odd numbers are not rounded
filters+="setpts=PTS/$SPEED,fps=$FPS,"

if [[ $OUT == *.webp ]]; then
  ((DENOISE)) && filters+="hqdn3d=3:2:5:4," # less than for a GIF, whose few colours hide it
  filters+="scale=$WIDTH:-1:flags=lanczos,tpad=stop_mode=clone:stop_duration=$HOLD"
  ffmpeg -v error -y -ss "$START" ${DURATION:+-t "$DURATION"} -i "$IN" -vf "$filters" -an \
    -c:v libwebp_anim -q:v "$QUALITY" -compression_level 6 -loop 0 "$OUT"
  echo "$OUT: $WIDTH pixels wide at $FPS fps, $(du -h "$OUT" | cut -f1)"
  exit
fi

((DENOISE)) && filters+="$denoise,"
filters+="scale=$WIDTH:-1:flags=lanczos,split[a][b];[a]palettegen=$palettegen[p];[b][p]paletteuse=$paletteuse"

ffmpeg -v error -y -ss "$START" ${DURATION:+-t "$DURATION"} -i "$IN" -filter_complex "$filters" \
  -final_delay "$final_delay" "$OUT"
echo "$OUT: $(probe width,height "$OUT"), $(probe nb_read_frames -count_frames "$OUT") frames at $FPS fps," \
  "$(du -h "$OUT" | cut -f1)"
