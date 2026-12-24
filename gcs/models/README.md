# Detector weights

Weights are not in git. The detector of the demo comes with the release, and `../../scripts/download_assets.sh` puts it
into `downloads/` at the top of the repository. Pass it to the ground station with `--weights`.

Without `--weights`, `scripts/gcs.py` takes the first of these:

1. the file in the environment variable `DRONE_GCS_WEIGHTS`
2. `drone_sar_yolo26n.pt` in this folder, the fine-tuned detector
3. `yolo26n.pt` in this folder, the stock YOLO26n

`DRONE_GCS_MODELS` names another folder for the last two.

`scripts/train_detector.py` starts from the stock model, and `scripts/eval_detector.py` compares with it. To get it, in
this folder:

```bash
curl -LO https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt
```

The training writes its result here too, as `detector.pt` unless `--out` says otherwise, with its scores and curves next
to it. All of these weights are AGPL-3.0, like Ultralytics itself.
