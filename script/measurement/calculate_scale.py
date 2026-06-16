import numpy as np
import open3d as o3d
from pathlib import Path

'''
#pcd = o3d.io.read_point_cloud("/home/aiot-garage/Documents/IML-HVAC-Mapping-Suzy-03-2026/AIoTGarageProject/HVAC_Mapping/data/sessions/session_20260413_124754/seg_004/exp_027/final_output/dense_pointcloud.ply")
pcd = o3d.io.read_point_cloud("/home/aiot-garage/Documents/IML-HVAC-Mapping-Suzy-03-2026/AIoTGarageProject/HVAC_Mapping/data/sessions/session_20260413_124754/seg_003/exp_026/final_output/dense_pointcloud.ply")
pts = np.asarray(pcd.points)
print(pts.max(axis=0) - pts.min(axis=0))


# get depth in overlap frames
frame_seg0 = Path("/home/aiot-garage/Documents/IML-HVAC-Mapping-Suzy-03-2026/AIoTGarageProject/HVAC_Mapping/data/sessions/session_20260413_124754/seg_003/exp_026/frames/frame_000044")
frame_seg1 = Path("/home/aiot-garage/Documents/IML-HVAC-Mapping-Suzy-03-2026/AIoTGarageProject/HVAC_Mapping/data/sessions/session_20260413_124754/seg_004/exp_027/frames/frame_000011")

depth0 = np.load(str(list(frame_seg0.glob("depth_*.npy"))[0]))
depth1 = np.load(str(list(frame_seg1.glob("depth_*.npy"))[0]))

valid0 = (depth0 > 0) & np.isfinite(depth0)
valid1 = (depth1 > 0) & np.isfinite(depth1)

print(f"seg0 median depth: {np.median(depth0[valid0]):.4f}")
print(f"seg1 median depth: {np.median(depth1[valid1]):.4f}")
print(f"scale (seg1→seg0): {np.median(depth0[valid0]) / np.median(depth1[valid1]):.4f}")

#result:0.5269
'''



poses0 = np.load("/home/aiot-garage/Documents/IML-HVAC-Mapping-Suzy-03-2026/AIoTGarageProject/HVAC_Mapping/data/sessions/session_20260413_124754/seg_003/exp_026/mast3r_output/poses.npy")
poses1 = np.load("/home/aiot-garage/Documents/IML-HVAC-Mapping-Suzy-03-2026/AIoTGarageProject/HVAC_Mapping/data/sessions/session_20260413_124754/seg_004/exp_027/mast3r_output/poses.npy")
'''
print("seg0 poses shape:", poses0.shape)
print("seg1 poses shape:", poses1.shape)

# Tail frames torward(Z-axis) = camera facing)
print("seg0 tail toward:")
for p in poses0[-15:]:
    print(" ", p[:3, 2])  # 3rd col, z-axis

print("seg1 tail toward:")
for p in poses1[-15:]:
    print(" ", p[:3, 2])
'''

pos0 = poses0[40:50, :3, 3]   # (10, 3) seg0 coordinator system
pos1 = poses1[0:20, :3, 3] * 0.5269  # (20, 3) seg1 coordinator system, 0.5448

fwd0 = poses0[40:50, :3, 2]   # (10, 3)
fwd1 = poses1[0:20, :3, 2]    # (20, 3)

# 1. generate frames pair
idx = np.round(np.linspace(0, len(pos1) - 1, len(pos0))).astype(int)

# 2. resampled segment1's make aligned to seg0
pos1_resampled = pos1[idx]    # (10, 3)
fwd1_resampled = fwd1[idx]    # (10, 3)

# 3. add 3D restriction
k = 1.0
pts0 = np.vstack([pos0, pos0 + k * fwd0])                                 # (20, 3)
pts1_aligned = np.vstack([pos1_resampled, pos1_resampled + k * fwd1_resampled]) # (20, 3) 

# 4. SVD Procrustes
mu0 = pts0.mean(axis=0)
mu1 = pts1_aligned.mean(axis=0)


H = (pts1_aligned - mu1).T @ (pts0 - mu0) 
U, S, Vt = np.linalg.svd(H)

R = Vt.T @ U.T

#Reflection
if np.linalg.det(R) < 0:
    Vt[-1, :] *= -1
    R = Vt.T @ U.T
    
t = mu0 - R @ mu1

# 5.4x4 final matrix
T_init = np.eye(4)
T_init[:3, :3] = R
T_init[:3, 3] = t

print("T_init:")
print(T_init)



