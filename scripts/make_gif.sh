#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

usage() {
  cat <<'END'
Make a GIF from a video with ffmpeg.

  scripts/make_gif.sh sim/runs/demo/mission.mp4 flight.gif --start 9.4 --duration 7.5 --colors 64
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

The GIFs of the main README come from one flight (sar_mission.py --video --video_size 1920 1080, gcs.py --record), one
walk (rescue_finale.py --video), and the flight replayed in a larger window (gcs.py --replay runs/gifs/link.dgcrec
--replay-speed 1 --size 2050x1350 --headless). The replay was saved without loss, but its dashboard.mp4 works too:

  scripts/make_gif.sh sim/runs/gifs/mission.mp4 docs/media/flight.gif --start 9.4 --duration 7.5 --speed 1.5 \
      --width 944 --colors 64 --dither bayer5
  scripts/make_gif.sh sim/runs/finale_gifs/rescue.mp4 docs/media/finale.gif --start 23 --duration 10.28 --hold 1 \
      --width 884 --fps 12.5 --colors 32 --dither bayer5
  scripts/make_gif.sh gcs/runs/gifs_2050/dashboard.mp4 docs/media/detection.gif --dashboard --no-denoise \
      --start 97.08 --duration 8.58 --speed 1.43 --crop 642:508:11:49 --width 642 --fps 12
  scripts/make_gif.sh gcs/runs/gifs_2050/dashboard.mp4 docs/media/hero.gif --dashboard --no-denoise \
      --start 28.75 --speed 24 --hold 1 --crop 1387:1301:663:49 --width 1387 --fps 12

The start times fit that flight; look yours up in the video. How docs/media/slam.gif is made is in indoor/README.md.
END
}

[[ ${1:-} == -h || ${1:-} == --help ]] && { usage; exit 0; }
(($# >= 2)) || { usage >&2; exit 2; }
IN=$1 OUT=$2
shift 2
START=0 DURATION="" CROP="" WIDTH=800 FPS=15 SPEED=1 COLORS="" DITHER="" DENOISE=1 DASHBOARD=0 HOLD=0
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
((DENOISE)) && filters+="$denoise,"
filters+="scale=$WIDTH:-1:flags=lanczos,split[a][b];[a]palettegen=$palettegen[p];[b][p]paletteuse=$paletteuse"

ffmpeg -v error -y -ss "$START" ${DURATION:+-t "$DURATION"} -i "$IN" -filter_complex "$filters" \
  -final_delay "$final_delay" "$OUT"
echo "$OUT: $(probe width,height "$OUT"), $(probe nb_read_frames -count_frames "$OUT") frames at $FPS fps," \
  "$(du -h "$OUT" | cut -f1)"
