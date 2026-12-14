# MAVERIC

MAVERIC is a Python and PyTorch prototype for modeling driving behavior. It explores how a shared representation of driving style can inform predictions about following distance, lane changes, and speed.

## Repository layout

| File | Purpose |
| --- | --- |
| [Model.py](Model.py) | Defines the combined model and its training methods. |
| [FollowingDistancePredictor.py](FollowingDistancePredictor.py) | Estimates following distance. |
| [LaneChangePredictor.py](LaneChangePredictor.py) | Defines the lane-change prediction component. |
| [VelocityPredictor.py](VelocityPredictor.py) | Defines the speed prediction component. |
| [StylePredictor.py](StylePredictor.py) | Defines the driving-style prediction component. |
| [MutualInformation.py](MutualInformation.py) | Defines the mutual-information component used by the combined model. |
| [main.py](main.py) | Reads and prints recorded telemetry from a JSON file once per second. |

## Current status

The repository contains the model components and a separate telemetry reader. Training and evaluation require additional setup. The reader uses an absolute Windows path, so running it locally requires pointing it at your own telemetry JSON file. PyTorch is used by the model modules, and pandas is used by the reader.

[Project website](https://sites.google.com/view/maveric2024/hlavna)
