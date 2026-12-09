# Smart Weed Spraying

Code, training logs and results for the paper "Timing-aware spot spraying with deep-learning weed detection: per-nozzle spray windows and a latency-quantile speed limit" by Omkar Chavan and Swagatika Sahoo, Indian Institute of Information Technology Dharwad.

The work is software only. No physical sprayer, embedded board or valve was used.

## Repository layout

| Path | Content |
|---|---|
| `paper_simulation/` | simulator, experiment scripts (E1 to E11), raw results and figures of the paper |
| `outputs/weed_train-2/` | YOLOv8n training run used in the paper: 50 epochs, seed 0, settings (`args.yaml`), per-epoch log (`results.csv`), curves, confusion matrices and weights |
| `models/weed_detector.pt` | the selected checkpoint (same file as `outputs/weed_train-2/weights/best.pt`) |
| `runs/detect/outputs/multi_seed/` | two shorter check runs with seed 1: `weed_seed_1` (50-epoch schedule, stopped after 5 epochs) and `weed_seed_1-2` (complete 5-epoch schedule) |
| `src/`, `simulation/`, `experiments/` | first software prototype: detector wrapper, delay model, EDF scheduler and virtual nozzles |
| `data/data.yaml` | dataset configuration for training |
| `data/synthetic/` | synthetic delay data of the first prototype (generated values, not measurements) |

## Reproduce the simulation results

```bash
cd paper_simulation
pip install -r requirements.txt
python experiments.py results
python ablations.py results
python diagrams.py results
python detector_figure.py ../outputs/weed_train-2 results
```

See `paper_simulation/README.md` for details.

## Detector training

The detector was trained on the weed-crop-aerial dataset of the Roboflow 100 benchmark (823 training, 235 validation and 118 test images; classes crop and weed). Download the dataset in YOLO format, set `path` in `data/data.yaml` to its folder, and run:

```bash
yolo detect train data=data/data.yaml model=yolov8n.pt imgsz=640 epochs=50 batch=8 seed=0 deterministic=True
yolo detect val model=outputs/weed_train-2/weights/best.pt data=data/data.yaml split=test
```

The runs in this repository used Ultralytics 8.4.177 on a desktop CPU.

| Run | Seed | Epochs | Validation mAP@0.50 |
|---|---|---|---|
| `outputs/weed_train-2` (final model, best epoch 48) | 0 | 50 | 0.762 |
| `multi_seed/weed_seed_1` (stopped after epoch 5) | 1 | 5 of 50 | 0.584 |
| `multi_seed/weed_seed_1-2` | 1 | 5 | 0.652 |

## First prototype

The folders `src/`, `simulation/` and `experiments/` hold the first prototype, which used a single non-preemptive EDF queue. Its timing values are synthetic:

```bash
pip install -r requirements.txt
python -m src.generate_delay_data
python -m src.train_delay_model
python -m simulation.run_simulation
```

## License

MIT, see `LICENSE`.
