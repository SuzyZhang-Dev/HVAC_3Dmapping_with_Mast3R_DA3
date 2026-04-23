# read_factory_calib.py
import depthai as dai
import json

with dai.Device() as dev:
    calib = dev.readCalibration()
    
    # Left mono (CAM_B)
    K_left = calib.getCameraIntrinsics(dai.CameraBoardSocket.CAM_B, 640, 480)
    D_left = calib.getDistortionCoefficients(dai.CameraBoardSocket.CAM_B)
    
    # Right mono (CAM_C) — for baseline
    K_right = calib.getCameraIntrinsics(dai.CameraBoardSocket.CAM_C, 640, 480)
    
    # Stereo extrinsics: baseline in left-to-right translation
    extrinsics = calib.getCameraExtrinsics(
        dai.CameraBoardSocket.CAM_B, dai.CameraBoardSocket.CAM_C)
    # extrinsics is 4x4 matrix, 4th column is translation (unit cm)
    import numpy as np
    T = np.array(extrinsics)[:3, 3] / 100.0  # cm -> m
    baseline_m = float(np.linalg.norm(T))
    
    print(f"Left K  = {K_left}")
    print(f"Left D  = {D_left}")
    print(f"Baseline = {baseline_m:.4f} m  (spec: ~0.075 m)")
    
    out = {
        "fx": K_left[0][0], "fy": K_left[1][1],
        "cx": K_left[0][2], "cy": K_left[1][2],
        "width": 640, "height": 480,
        "baseline_m": baseline_m,
        "distortion": list(D_left),
    }
    with open("stereo_intrinsics_factory.json", "w") as f:
        json.dump(out, f, indent=2)
    print("saved -> stereo_intrinsics_factory.json")