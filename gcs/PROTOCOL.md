# The link between the drone and the ground station

The simulator sends, the ground station listens. Nothing goes back. Both ends are in this repository (`Sender` and
`Receiver` in [`drone_gcs/link.py`](drone_gcs/link.py)) and need only Python and NumPy. This page is enough to write
another sender.

## Connection

The ground station listens on a stream socket and accepts any number of senders. The address is the same on both ends:

| Address | |
|---|---|
| `unix:$XDG_RUNTIME_DIR/drone_gcs.sock` | the default, or `unix:/tmp/drone_gcs-<user id>.sock` if there is no such folder |
| `tcp://host:port` | for a simulator in a container or on another computer, for example `tcp://127.0.0.1:47800` |

`gcs.py --addr`, `Sender(address)` or the environment variable `DRONE_GCS_ADDR` change it.

## Frame

Every message is one frame. All numbers are little-endian.

| Offset | Bytes | |
|---|---|---|
| 0 | 4 | the characters `DGC1` |
| 4 | 4 | H, the length of the header, uint32, at most 8 MiB |
| 8 | 8 | P, the length of the payload, uint64, at most 1 GiB |
| 16 | H | the header, a JSON object in UTF-8 |
| 16 + H | P | the payload: the arrays, each at the offset that the header gives |

A header, here with line breaks and without the numbers of the camera:

```json
{"proto": "drone_gcs", "v": 1, "type": "CAMERA", "seq": 812, "drone_id": 0, "sender": "isaac",
 "wall_time": 1793541234.5, "fields": {"t": 81.2, "K": [], "pos": [], "quat": []},
 "buffers": [
  {"name": "rgb", "dtype": "|u1", "shape": [480, 640, 3], "offset": 0, "nbytes": 921600, "encoding": "raw"},
  {"name": "depth", "dtype": "<f4", "shape": [480, 640], "offset": 921600, "nbytes": 1228800, "encoding": "raw"}]}
```

| Key | |
|---|---|
| `proto`, `v` | always `drone_gcs` and 1 |
| `type` | one of the messages below |
| `seq` | counts the messages of a sender. It goes on after a reconnect, so a gap means lost messages |
| `drone_id` | which drone this is about, from 0 |
| `sender`, `wall_time` | name of the sender, and its clock when it wrote the frame (Unix time in seconds) |
| `fields` | the small values, in plain JSON. NaN and infinity are sent as `null` |
| `buffers` | the arrays in the payload |

`dtype` is NumPy's name of the type with its byte order, such as `<f4`, `<f8`, `|u1` or `|b1`. Only booleans, integers
and floats are allowed. A `raw` array is stored row by row, and `offset` is a multiple of 8. The other encoding is
`jpeg`, for images. Then `shape` is the shape of the decoded image and `nbytes` the compressed size.

The ground station closes the connection when a frame breaks these rules. It ignores fields it does not know, and only
counts messages of an unknown type.

## Units and frames

| | |
|---|---|
| Units | metres, seconds, radians |
| `t` | simulation time in seconds, not the time of day |
| World | the frame of Isaac Sim, z up. The ground station takes +x as east and +y as north |
| Quaternions | **(w, x, y, z)**, unit length. `q` turns a vector of the local frame into the world: `v_world = R(q) v_local` |
| Drone | x forward, y left, z up |
| Camera | the optical frame of ROS: x right, y down, z into the scene |
| Pixels | pixel `(u, v)` covers `[u, u+1) × [v, v+1)`, so its centre is at `(u + 0.5, v + 0.5)`. For an intrinsic matrix with the centres on whole numbers, as in OpenCV, send `pixel_center` = 0 |
| Images | RGB, not BGR. Row 0 is the top |

## Messages

Fields in **bold** are required. Fields marked "array" go into the payload, the others into `fields`.

### HELLO

The first message of every connection: `name`, `protocol` (1), `pid`, `host`, `python`, `numpy` and `started` (Unix
time). It is for information only.

### MISSION

Announces a survey and sets up the map. Send it before the data.

| Field | Type | |
|---|---|---|
| **`mission_id`** | string | different for every mission |
| **`area`** | `{x_min, x_max, y_min, y_max}`, m | the survey area. The coverage is measured in it |
| **`resolution`** | m | cell size of the height map |
| `name` | string | shown on the dashboard and in the report |
| `planned_path` | array, float64 (N, 3), m | the waypoints. `wp_index` in TELEMETRY counts its rows |
| `survey_altitude` | m, world z | only copied to `summary.json` |
| `ground_z` | m, world z | height of the ground, used where the map is still empty (default 0) |
| `z_range` | [min, max], m | fixed colour scale of the height map (default: from the data) |
| `padding` | m | how far the map reaches past the area (default 15 % of the longer side, at least 4 m), rounded up to whole cells |
| `photo_resolution` | m | cell size of the photo map (default half of `resolution`) |
| `home` | [x, y, z], m | the landing pad, drawn as an H |
| `seed`, `terrain_seed` | int or null | copied to `summary.json`: which site and which terrain it was. A null `terrain_seed` is the standard terrain |

The centres of the map cells lie at `x_min + k · resolution`, and the same in y. A ray grid with that spacing then hits
the middle of the cells and not their edges. Above 4 million cells the map gets a coarser resolution, a whole multiple
of the one asked for.

A MISSION with the id of the current one is ignored. One with another id starts a new map, and the ground station first
writes the report of the old mission, if it had data, to `runs/<name>/mission<k>_<mission name>/`. Several drones share
a mission by using the same id.

TELEMETRY, SCAN, CAMERA and END should carry the `mission_id` too. The ground station ignores them when it is not the
current one, so that late data of an old mission does not land on the new map. Without the field they are accepted.

### TELEMETRY

State of the drone. The Isaac Sim mission sends it 10 times a second.

| Field | Type | |
|---|---|---|
| **`t`** | s | |
| **`pos`** | [x, y, z], m, world | |
| **`quat`** | [w, x, y, z] | drone to world |
| `vel` | [x, y, z], m/s, world | |
| `ang_vel` | [x, y, z], rad/s, world | used only by the simulated camera lag (`gcs.py --noise lag=...`) |
| `wp_index` | int | the waypoint it is flying to |
| `carrot` | [x, y, z], m, world | the moving target it follows |
| `phase` | string | shown on the dashboard: `takeoff`, `transit`, `survey`, `return`, `descent`, `touchdown`. With `landed` a card replaces the camera image |

### SCAN

Points on the ground from the drone's downward rays. They build the height map.

| Field | Type | |
|---|---|---|
| **`t`** | s | |
| **`points`** | array, float32 (N, 3), m, world | infinity or NaN where a ray hit nothing |
| `valid` | array, bool (N) | leaves out more points |
| `origin` | [x, y, z], m, world | position of the sensor. Not used |

### CAMERA

An image. It goes onto the photo map and to the detector. Send every image once, because each copy counts as another
sighting.

| Field | Type | |
|---|---|---|
| **`t`** | s | time of the exposure |
| **`rgb`** | array, uint8 (H, W, 3) | `raw` or `jpeg` |
| **`K`** | 3 × 3 list, px | intrinsic matrix |
| **`pos`** | [x, y, z], m, world | optical centre |
| **`quat`** | [w, x, y, z] | camera to world |
| `depth` | array, float32 (H, W), m | distance to the image plane, not along the ray. 0, negative, NaN and infinity mean no depth, and anything nearer than 0.5 m (`gcs.py --depth-min`) is taken for the drone itself. Without depth the pixels are projected onto the height map |
| `width`, `height` | px | default: the size of `rgb` |
| `pixel_center` | 0.5 or 0 | see [Units and frames](#units-and-frames) (default 0.5) |
| `frame_id` | int | number of the image |
| `camera` | string | name of the camera (default `cam0`) |
| `convention` | string | always `ros_optical`. Not read |
| `gt_boxes` | list | for tests: the true boxes in this image, `{"class", "box": [x1, y1, x2, y2]}` in pixels. `gcs.py --detector gt` uses them in place of a detector |

### GT_OBJECTS

The true objects, for the scorecard in the report. They are never used for the map or the detection. A new list replaces
the old one, and it stays valid when the mission changes.

| Field | Type | |
|---|---|---|
| **`objects`** | list | `{"id", "class", "pos": [x, y, z]}` with `pos` at the centre of the object on the ground, in the world. Further keys, such as `size` and `yaw`, are copied to `detections.json` |

### GT_TERRAIN

The true height of the ground, for the map error in the report. It stays valid like GT_OBJECTS.

| Field | Type | |
|---|---|---|
| **`heights`** | array, float32 (ny, nx), m, world z | row 0 is the south, NaN is unknown |
| **`x_min`**, **`y_min`** | m, world | outer corner of cell (0, 0) |
| **`resolution`** | m | cell size |

The report compares it with the map at the centres of the map cells. The two match best when both grids have their cell
centres in the same places.

### END

The mission is over. With `--headless` or `--exit-on-end` the ground station then writes its report and quits.

| Field | Type | |
|---|---|---|
| **`reason`** | string | `landed`, `complete`, `crashed`, `aborted`, `timeout` or another word |
| `t` | s | |
| `stats` | object | copied to `summary.json`. `stats.closest_approach.closest_m`, the smallest distance to an obstacle, also goes into the scorecard |

## When the connection is slow or breaks

A ground station that starts late, or again, knows nothing. So after every connect the sender first writes HELLO, then
the MISSION, GT_OBJECTS and GT_TERRAIN that its next message belongs to, then what is waiting. Older data is not sent
again, and the new station starts with an empty map.

`Sender` is made for a simulation loop:

- The `send_*` calls copy their data into a queue and return at once. `send_end` waits up to 2 s until the queue is
  empty. They never raise an error. They log it and return `False`.
- A thread writes the messages in the order of the calls. It tries to reconnect every 0.2 to 2 s, and gives up a
  connection when a write hangs for 5 s.
- When the ground station is slow or absent, the queue drops its oldest data. It holds 2 CAMERA, 256 SCAN and 512
  TELEMETRY messages and at most 256 MB, and over that size the images go first. The other messages are never dropped.

`Receiver` keeps every message until the ground station takes it, except that only the 3 newest images wait.

## From Isaac Lab

`IsaacLabStreamer` in [`drone_gcs/isaac_bridge.py`](drone_gcs/isaac_bridge.py) does all of this. Isaac Lab 3.0 stores
quaternions as (x, y, z, w), so they have to be reordered.

| Isaac Lab, environment `i` | Send as |
|---|---|
| `robot.data.root_pos_w[i]`, `root_lin_vel_w[i]`, `root_ang_vel_w[i]` | TELEMETRY `pos`, `vel`, `ang_vel` |
| `robot.data.root_quat_w[i]` | TELEMETRY `quat`, reordered |
| `ray_caster.data.ray_hits_w[i]` | SCAN `points` |
| `camera.data.pos_w[i]`, `intrinsic_matrices[i]` | CAMERA `pos`, `K` |
| `camera.data.quat_w_ros[i]` | CAMERA `quat`, reordered |
| `camera.data.output["rgb"][i]` | CAMERA `rgb` |
| `camera.data.output["distance_to_image_plane"][i]` | CAMERA `depth`, not `distance_to_camera` |
| `camera.frame[i]` | CAMERA `frame_id`. When it has not changed there is no new image |

The other two camera conventions of Isaac Lab, after reordering to (w, x, y, z), with ⊗ as the quaternion product:

- `quat_w_world`, x into the scene and z up: `q ⊗ (0.5, −0.5, 0.5, −0.5)`
- `quat_w_opengl`, y up and z out of the scene: `q ⊗ (0, 1, 0, 0)`

`camera_quat_to_ros` in [`drone_gcs/geometry.py`](drone_gcs/geometry.py) computes both.

With `async_rendering` of the OVRTX renderer the image is one capture old. Its pose, intrinsics and frame number are
then in `camera.data.info["rgb"]["capture"]`, and the live ones do not fit it.

If there are several environments, subtract `env.scene.env_origins[i]` from all positions.

## Recordings

`gcs.py --record` saves the frames it receives, and `gcs.py --replay` reads them in place of the link
([`drone_gcs/recording.py`](drone_gcs/recording.py)). The file starts with the 8 bytes `DGCREC1\n`. Then comes, for
every frame:

| Bytes | |
|---|---|
| 8 | when it arrived, Unix time in seconds, float64 |
| 4 | number of the connection, from 1, uint32 |
| 16 + H + P | the frame as it was received |

A file name that ends in `.gz` is compressed with gzip.
