import pickle
import numpy as np

# 12 degree pitch correction (camera looks down)
pitch_deg = -12.0
pitch_rad = np.radians(pitch_deg)

# Rotation matrix to correct for camera pitch (rotate around X axis)
R_pitch = np.array([
    [1,               0,                0],
    [0,  np.cos(pitch_rad), np.sin(pitch_rad)],
    [0, -np.sin(pitch_rad), np.cos(pitch_rad)]
])

R = np.array([
    [-0.0120859456, -0.999645063,   0.0237423075],
    [-0.2245196337, -0.020424792,  -0.9742554684],
    [ 0.9743946725, -0.0171054085, -0.2241931211]
])

t = np.array([0.0031754098, -0.0430357056, -0.0705291538])

# Apply pitch correction to R
R_corrected = R_pitch @ R

lidar2cam = np.eye(4)
lidar2cam[:3, :3] = R_corrected
lidar2cam[:3,  3] = t

cam2img = np.array([
    [1012.0130650250421,    0.0,             982.5106701441163,  0.0],
    [   0.0,            1012.7601360669327,  527.664866512805,   0.0],
    [   0.0,               0.0,               1.0,              0.0],
    [   0.0,               0.0,               0.0,              1.0]
])

lidar2img = cam2img @ lidar2cam

cam_info = {
    'data_list': [
        {
            'images': {
                'CAM2': {
                    'img_path': 'demo.jpg',
                    'cam2img': cam2img.tolist(),
                    'lidar2cam': lidar2cam.tolist(),
                    'lidar2img': lidar2img.tolist()
                }
            }
        }
    ]
}

with open('demo_cam_info.pkl', 'wb') as f:
    pickle.dump(cam_info, f)

print("Saved demo_cam_info.pkl")
