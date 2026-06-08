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

    # --- IMU -> camera extrinsic rotation, for the IMU rotation prior (my_imu.R_IC) ---
    # my_imu uses R_wc = R_wi @ R_IC with R_IC = camera->IMU rotation.
    # depthai getImuToCameraExtrinsics gives IMU->camera (R_i2c), so R_IC = R_i2c.T
    R_ic = None
    try:
        imu2cam = np.array(calib.getImuToCameraExtrinsics(dai.CameraBoardSocket.CAM_B))
        R_i2c = imu2cam[:3, :3]
        R_ic = R_i2c.T                      # camera -> IMU
        np.save("R_ic.npy", R_ic)
        print("IMU->cam rotation (R_i2c) =\n", np.round(R_i2c, 4))
        print("saved -> R_ic.npy  (camera->IMU = R_i2c.T ; point MY_IMU_RIC at it)")
    except Exception as e:
        print(f"[WARN] getImuToCameraExtrinsics failed: {e}")
        try:
            cam2imu = np.array(calib.getCameraToImuExtrinsics(dai.CameraBoardSocket.CAM_B))
            R_ic = cam2imu[:3, :3]
            np.save("R_ic.npy", R_ic)
            print("saved -> R_ic.npy via getCameraToImuExtrinsics (camera->IMU)")
        except Exception as e2:
            print(f"[WARN] getCameraToImuExtrinsics also failed: {e2}")
            print("  IMU/extrinsic-related calib methods:",
                  [m for m in dir(calib) if 'mu' in m.lower() or 'xtrins' in m.lower()])

    out = {
        "fx": K_left[0][0], "fy": K_left[1][1],
        "cx": K_left[0][2], "cy": K_left[1][2],
        "width": 640, "height": 480,
        "baseline_m": baseline_m,
        "distortion": list(D_left),
        "R_ic_camera_to_imu": (R_ic.tolist() if R_ic is not None else None),
    }
    with open("stereo_intrinsics_factory.json", "w") as f:
        json.dump(out, f, indent=2)
    print("saved -> stereo_intrinsics_factory.json")