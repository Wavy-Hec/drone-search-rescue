# The disaster site

This package puts people and objects on the survey terrain, and a camera under the drone.

![Six people of the site: sitting against a block, waving, lying on the side, lying on the back, pointing, walking](../../../docs/images/sar_people_natural.jpg)

From `sim/`, in the environment `env_isaaclab`:

```bash
python scripts/sar_preview.py --no_sim               # a map of the site and the list of its objects, no GPU
python scripts/sar_preview.py --seed 3 --closeups    # pictures of another site and of its people, about 2 minutes
python scripts/gen_yolo_dataset.py                   # 2,118 labelled images of 44 sites, about 7 minutes
```

The seed decides where everything stands ([`scenario.py`](scenario.py)). Objects lie on the ground without
overlapping, and at least 40 % of the people are next to a wall, a block or another high step. The demo site, seed 0,
has 9 victims, 2 responders and 34 other objects. The detector was trained on the seeds 1000 to 1035 and tested on
2000 to 2006, so it has not seen the sites with small numbers.

`ground_truth.json` lists the class, position, size and pose of every object. The ground station uses it only to score
itself.

The people are characters of Isaac Sim. Each pose is one frame of Isaac Sim's own animations, transferred to the
character, adjusted a little and saved as a rigid figure ([`people.py`](people.py)). So the people do not move.

<p align="center">
  <img src="../../../docs/images/sar_drone_frame.jpg" width="480"
       alt="An image of the drone's camera with labelled boxes around a person lying on the gravel, a forklift and two crates">
</p>

*An image of the drone's camera with the labels from the simulator. From 7.4 m, the shoulders of a lying person are 26
to 29 pixels wide.*

The trees have no label, so the detector never learns them. The first start downloads about 0.5 GB of models into
`~/.cache/drone_lab/isaac_assets`. The variable `DRONE_LAB_ASSET_CACHE` moves that folder.
