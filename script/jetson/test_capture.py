import depthai as dai
import time

target_fps = 30

pipeline = dai.Pipeline()

# CAM_A: RGB color camera, CAM_B: left mono, CAM_C: right mono
mono_left  = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
mono_right = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
stereo     = pipeline.create(dai.node.StereoDepth)

# camera configuration
mono_left.requestFullResolutionOutput(fps=target_fps).link(stereo.left)
mono_right.requestFullResolutionOutput(fps=target_fps).link(stereo.right)

# StereoDepth configuration
stereo.setLeftRightCheck(True)
stereo.setExtendedDisparity(False)
stereo.setSubpixel(False)
stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.DENSITY)

leftQueue  = stereo.rectifiedLeft.createOutputQueue()
rightQueue = stereo.rectifiedRight.createOutputQueue()
depthQueue = stereo.depth.createOutputQueue()

pipeline.start()

# warmup: discard first 3s to wait for pipeline to stabilize
print("Warming up...")
warmup_end = time.time() + 3
while time.time() < warmup_end:
    leftQueue.get()
    rightQueue.get()
    depthQueue.get()

print("Pipeline running. Press Ctrl+C to stop.\n")
frame_count  = 0
t_start      = time.time()
max_delta_ms = 0.0

try:
    while pipeline.isRunning():
        f_left  = leftQueue.get()
        f_right = rightQueue.get()
        f_depth = depthQueue.get()

        ts_left  = f_left.getTimestamp().total_seconds()
        ts_right = f_right.getTimestamp().total_seconds()
        delta_ms = abs(ts_left - ts_right) * 1000
        if delta_ms > max_delta_ms:
            max_delta_ms = delta_ms

        frame_count += 1
        elapsed = time.time() - t_start

        if frame_count % 30 == 0:
            fps = frame_count / elapsed
            print(f"[{elapsed:6.1f}s] frames={frame_count:4d}  "
                  f"fps={fps:.1f}  max_ts_delta={max_delta_ms:.3f}ms  "
                  f"depth_shape={f_depth.getFrame().shape}")

except KeyboardInterrupt:
    elapsed = time.time() - t_start
    fps = frame_count / elapsed
    print(f"\n--- Summary ---")
    print(f"Total frames : {frame_count}")
    print(f"Elapsed      : {elapsed:.1f}s")
    print(f"Avg FPS      : {fps:.1f}  {'✓' if fps >= target_fps * 0.95 else '✗ unstable!'}")
    print(f"Max TS delta : {max_delta_ms:.3f}ms  "
          f"{'✓' if max_delta_ms < 1.0 else '✗ > 1ms!'}")