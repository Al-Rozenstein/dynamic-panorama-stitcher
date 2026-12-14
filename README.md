This project implements an end-to-end computer vision pipeline that transforms raw panning video into a moving-viewpoint panoramic mosaic, dynamically rendering how the camera's perspective shifts across a scene over time. Built in Python with NumPy, SciPy, and OpenCV, the system detects scale-invariant corners via a custom multi-scale Harris-Laplace detector, tracks correspondences across consecutive frames using pyramidal Lucas-Kanade optical flow with forward-backward consistency filtering, and estimates inter-frame rigid transformations using a custom 2-point RANSAC solver refined via SVD least squares. Accumulated global transforms are stabilized relative to a reference frame to eliminate vertical jitter and rotational drift while preserving horizontal camera motion, before projecting and stitching vertical slits onto a dynamically sized global canvas.

input example:
https://github.com/user-attachments/assets/ee5c8c09-cb9d-4560-a341-a7853aaa699e

output example:
https://github.com/user-attachments/assets/7c59b567-53f3-4ee0-b8bf-05ea274459fe
