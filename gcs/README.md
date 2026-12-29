# The ground station

This program watches the drone. While the drone flies over the site, it builds a height map and a photo map from what
the drone sends, finds people and objects in the camera images with a YOLO detector, and marks each of them on the map
with a pin. After the landing it writes a report. The drone comes from Isaac Sim ([`../sim`](../sim/README.md)) or from
a small simulated one that needs no GPU.

![The ground station 75 seconds into the mission: on the left the drone's camera with boxes around three people and a forklift, on the right the height map with the flown path and the pins](docs/images/dashboard_isaac.png)

75 seconds into the mission in Isaac Sim. The grey part of the map has not been scanned yet. Boxes marked "edge" are cut
off by the border of the image and do not become pins.

## Run it

It needs the environment `vision` from the [main README](../README.md#run-it). All commands are for this folder.

**Without a GPU**, in two terminals:

```bash
python scripts/gcs.py --detector blob --name my_demo    # the ground station, waits for the drone
python scripts/fake_drone.py --speedup 4                # the drone; at speed 1 the flight takes 3 minutes
```

![The map during a flight of the simulated drone: the height map fills in along the path, and a pin appears on each coloured object](../docs/media/standin_mission.gif)

This drone flies over a made-up landscape with coloured shapes for people, cars, tents and tarps. YOLO does not know
those, so `--detector blob` looks for the colours.

**With Isaac Sim**, `../scripts/run_demo.sh` starts both sides. By hand, after `../scripts/download_assets.sh` has
fetched the models:

```bash
# terminal 1, here, in the environment vision
python scripts/gcs.py --name live --weights ../downloads/drone_sar_yolo26n.pt --exit-on-end

# terminal 2, in ../sim, in the environment env_isaaclab
python scripts/sar_mission.py --checkpoint ../downloads/arl-robot-1_policy.pt --viz kit --video --out live

# afterwards, here: a video of both sides next to each other
python scripts/compose_video.py --gcs runs/live --sim ../sim/runs/live
```

[One frame of that video](../sim/docs/images/sar_mission_demo.jpg). With `--headless` the ground station opens no window and
only records.

Keys: `m` changes the map (height, photo, coverage), `e` shows the mean or the highest value of each height cell, `g`
the true positions of the objects, `c` the camera of the next drone. `s` takes a screenshot. `q` or `Esc` writes the
report and quits.

## How it works

The simulator sends the drone's position, the points its scanner hits and the camera images over a local socket. A slow
ground station does not hold it up, old images are dropped instead. [PROTOCOL.md](PROTOCOL.md) describes the messages,
so another simulator can send them too.

The points become a height map with 25 cm cells. The pixels of the camera are projected onto the ground and become the
photo map. Their depth gives a second height map, which also has the trees, vehicles and people on it.

The detector runs on the CPU, because the simulator needs the GPU, and always takes the newest image. The depth inside a
box gives the place in the world. Detections of the same class close to each other count as one object: within 1.5 m for
people, 0.8 to 3 m for the rest. A pin is confirmed after two detections. `--min-rate` can also ask that the object was
detected in a given share of the images that should show it.

The code is in [`drone_gcs/`](drone_gcs) and the programs are in [`scripts/`](scripts), each with a `--help`. One of them,
[`find_people.py`](scripts/find_people.py), is the detector of the robot that [searches
buildings](../indoor/README.md#looking-for-people).

## What it writes

Each run gets a folder `runs/<name>/`. Start with `report.md`.

| File | |
|---|---|
| `report.md`, `summary.json` | people found, false alarms, errors, coverage, flight time |
| `detections.csv`, `detections.json` | every pin with its position, its confidence and how often it was seen |
| `final_map_elevation.png`, `final_map_photo.png`, `coverage.png` | the maps with the path and the pins |
| `maps/` | the maps as arrays; the walking robot plans its way on them |
| `trajectory.csv`, `coverage_timeline.csv` | the flight, and the coverage over time |
| `dashboard.mp4`, `dashboard_frames.csv` | the recorded window, and the simulation time of each frame |

| Height | Photo | Scan points per cell |
|---|---|---|
| ![Height map of the simulated drone's flight](docs/images/final_map_elevation.png) | ![Photo map of the same flight](docs/images/final_map_photo.png) | ![Coverage of the same flight](docs/images/coverage.png) |

These maps are from the drone that needs no GPU. All 10 objects were found, and the pins were 5 cm off on average.

## Results

One flight in Isaac Sim over the 40 × 40 m site with seed 0: 428 m in 6 min 16 s. I repeated it with two other
detectors. The last column uses the true boxes from the simulator, so its error comes from the geometry alone.

| | Fine-tuned YOLO26n | Stock YOLO26n | True boxes |
|---|---|---|---|
| People found in the survey area | 10 of 10 | 10 of 10 | 10 of 10 |
| All objects found | 40 of 41 | 10, it only knows people | 40 of 41 |
| False alarms | 0 | 31 | 0 |
| Pins off by, on average | 4 cm (people 6 cm) | 12 cm (people) | 4 cm |

The missing object is a person outside the survey area whom the camera never saw. An object counts as found when a pin
of its class is within 2 m of it.

All of the area was scanned and 99.8 % of it photographed. The height map is 10 cm off (RMSE), and 4 mm where the ground
has no steps. The detector took 21 ms per image on a Ryzen 7 9800X3D, with Isaac Sim on the same computer.

![The photo map of the flight with the path and 40 pins](docs/images/isaac_final_map_photo.png)

## The detector

It is YOLO26n, fine-tuned on images from the simulator to find people, vehicles, crates, barrels, pallets, cones and the
landing pad. The simulator also gives the labels. The 1,620 training images show 36 layouts of the site from 5 to 12 m
above the ground, in changing light and with changing ground.

![The drone's camera during the mission, with boxes around people, the forklift and barrels and their map coordinates](../docs/media/detection.webp)

In the simulator it finds nearly everybody. At a confidence of 0.25:

| People found | Fine-tuned | Stock YOLO26n |
|---|---|---|
| 7 layouts it was not trained on | 255 of 256, 1 false alarm | 107 of 256, 33 false alarms |
| along the path of the mission | 54 of 54, no false alarm | 31 of 54, 8 false alarms |

On the 7 layouts the mAP50 over all classes is 0.995 and the mAP50-95 is 0.939. A model trained on people who all
stretch their arms out sideways found 243 of the 256 ([examples](docs/images/detector_vs_tpose.jpg)).

![Three images along the path of the mission. On the left the fine-tuned model finds all five people and the objects, on the right the stock model finds three of the people](docs/images/detector_vs_coco.jpg)

### On real photos

There it fails. I tested both models on the 548 drone photos of the VisDrone validation set, which show 13,969 people:

| | Fine-tuned | Stock YOLO26n |
|---|---|---|
| People found | 227 (1.6 %) | 936 (6.7 %) |
| False alarms | 3,616 | 139 |

Most of these photos show city streets at an angle, and most people in them are smaller than 32 pixels, so both numbers
are low. On the first 50 photos, enlarged twice and cut into tiles, it was 11 % against 52 %. Training on simulator
images alone made the model worse on real ones, so a real flight needs one that has also seen real photos.

To repeat it, unpack the
[photos](https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip) into `~/data`:

```bash
D=~/data/VisDrone2019-DET-val
python scripts/visdrone_to_yolo.py --src $D --out $D/labels
python scripts/eval_external.py --images $D/images --labels $D/labels --person-ids 0,1 --no-tile \
    --weights ../downloads/drone_sar_yolo26n.pt
```

### Train it again

This takes about 15 minutes on an RTX 5080. It starts from the stock `yolo26n.pt` in [`models/`](models/README.md).

```bash
# in ../sim, in env_isaaclab: the images
python scripts/gen_yolo_dataset.py --out ../datasets/drone_sar_yolo_v2/capture

# here, in vision: the labels, the training, the scores
python scripts/seg_to_yolo.py --src ../datasets/drone_sar_yolo_v2/capture --out ../datasets/drone_sar_yolo_v2/yolo \
    --classes person,vehicle,crate,barrel,pallet,cone,landing_pad --min-area 100 --min-side 6 --max-truncation 0.6
python scripts/train_detector.py --data ../datasets/drone_sar_yolo_v2/yolo/data.yaml --epochs 100 \
    --out models/drone_sar_yolo26n.pt --offline
python scripts/eval_detector.py --data ../datasets/drone_sar_yolo_v2/yolo/data.yaml \
    --weights models/drone_sar_yolo26n.pt
```

## Record a flight and use it again

With one recorded flight you can try other settings without the simulator. A replay skips no image, however slow the
computer is, so the same settings give the same report.

```bash
python scripts/gcs.py --name flight --weights ../downloads/drone_sar_yolo26n.pt --exit-on-end --record
python scripts/gcs.py --replay runs/flight/link.dgcrec --weights ../downloads/drone_sar_yolo26n.pt \
    --headless --min-rate 0.2
```

A mission in Isaac Sim is about 8 GB. `--record FILE.gz` compresses it.

In the simulator the drone knows exactly where it is. `--noise pos=0.5,att=1` adds the errors of a real one, here a
drift of 0.5 m and 1°. The other errors are listed in [`drone_gcs/noise.py`](drone_gcs/noise.py), and
`scripts/noise_sweep.py` replays a flight at several levels of one of them.

I ran that on a flight of the drone that needs no GPU, with three seeds each. When its position drifts by 0.5 m
(standard deviation), the pins are 0.5 m off. At 1 m some objects get two pins, which gives 3 false alarms per flight on
average.

## What is missing

- The results in Isaac Sim are from one layout of the site. `../scripts/run_benchmark.sh --seeds 0-9` flies ten and puts
  them in one table, but I have not run it yet.
- The noise has not been tried on a flight in Isaac Sim.
- `eval_robustness.py` scores a detector on darker, blurred, hazy or partly covered images. It has not been run on this
  one.
- The map has one height per cell, so it cannot show what is under a roof or a tree.
- Several drones can share a map, but only one has flown so far.

## Tests

`python -m pytest tests` runs them, without a GPU, in the environment for the tests from the [main
README](../README.md#run-it).

## Licence

AGPL-3.0 ([LICENSE](LICENSE)), because the detector uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics),
which has that licence. The fine-tuned weights come from the YOLO26n weights and are AGPL-3.0 too. The part that the
simulator imports is MIT and does not use YOLO. Its files, `link.py` and what it needs, say so in their first lines.
