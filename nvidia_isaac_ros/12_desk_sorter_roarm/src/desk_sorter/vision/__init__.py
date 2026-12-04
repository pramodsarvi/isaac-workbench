"""Camera perception for the real arm: camera sources, table calibration (ArUco), object detectors, CameraWorld.

  camera.py       CameraSource: OpenCV USB webcam | image folder / video replay | synthetic (tests) | Isaac Sim camera
  geometry.py     CameraModel: table plane (z = 0, robot base frame) <-> image pixels (homography and/or K + R, t)
  aruco_board.py  printable ArUco sheet + board definition (marker corners in the robot base frame)
  detect.py       Detector: color (classical, fast) | owlv2 (open vocabulary, transformers) | vlm (02's Qwen server)
  synthetic.py    renders a top-down-ish image of objects on the table through a CameraModel (tests, mock demo)
"""
