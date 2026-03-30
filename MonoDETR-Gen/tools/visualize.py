import os
import cv2
import numpy as np
import glob

# Paths relative to MonoDETR-Gen root (parent of tools/), not cwd — so `python visualize.py`
# from tools/ still finds outputs/ and data/.
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
KITTI_IMG_DIR = os.path.join(_PROJECT_ROOT, 'data', 'KITTIDataset', 'training', 'image_2')
DETECTIONS_DIR = os.path.join(_PROJECT_ROOT, 'outputs', 'monodetr', 'outputs', 'data')
CALIB_DIR = os.path.join(_PROJECT_ROOT, 'data', 'KITTIDataset', 'training', 'calib')
OUTPUT_DIR = os.path.join(_PROJECT_ROOT, 'outputs', 'monodetr', 'visualizations')
SCORE_THRESH = 0.3

os.makedirs(OUTPUT_DIR, exist_ok=True)

def read_calib(calib_path):
    with open(calib_path) as f:
        for line in f:
            if line.startswith('P2:'):
                P2 = np.array(line.strip().split(' ')[1:], dtype=np.float32).reshape(3, 4)
                return P2
    return None

def project_3d_box(P2, x, y, z, h, w, l, ry):
    """Project 3D box corners to 2D image plane."""
    corners = np.array([
        [ l/2,  l/2, -l/2, -l/2,  l/2,  l/2, -l/2, -l/2],
        [ 0,    0,    0,    0,   -h,   -h,   -h,   -h  ],
        [ w/2, -w/2, -w/2,  w/2,  w/2, -w/2, -w/2,  w/2]
    ])
    R = np.array([[ np.cos(ry), 0, np.sin(ry)],
                  [ 0,          1, 0         ],
                  [-np.sin(ry), 0, np.cos(ry)]])
    corners = R @ corners
    corners[0] += x
    corners[1] += y
    corners[2] += z
    corners_h = np.vstack([corners, np.ones((1, 8))])
    pts = P2 @ corners_h
    pts = pts[:2] / pts[2]
    return pts.T.astype(int)

def draw_box(img, pts, color=(0, 255, 0), thickness=2):
    """Draw 3D box edges on image."""
    edges = [(0,1),(1,2),(2,3),(3,0),   # bottom
             (4,5),(5,6),(6,7),(7,4),   # top
             (0,4),(1,5),(2,6),(3,7)]   # sides
    for i, j in edges:
        p1, p2 = tuple(pts[i]), tuple(pts[j])
        cv2.line(img, p1, p2, color, thickness)

det_files = sorted(glob.glob(os.path.join(DETECTIONS_DIR, '*.txt')))
print(f"Found {len(det_files)} detection files")

for det_path in det_files:
    frame_id = os.path.splitext(os.path.basename(det_path))[0]
    img_path = os.path.join(KITTI_IMG_DIR, frame_id + '.png')
    calib_path = os.path.join(CALIB_DIR, frame_id + '.txt')

    if not os.path.exists(img_path) or not os.path.exists(calib_path):
        continue

    img = cv2.imread(img_path)
    P2 = read_calib(calib_path)

    with open(det_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 16:
                continue
            cls, score = parts[0], float(parts[15])
            if score < SCORE_THRESH:
                continue

            h, w, l = float(parts[8]), float(parts[9]), float(parts[10])
            x, y, z = float(parts[11]), float(parts[12]), float(parts[13])
            ry = float(parts[14])

            # Draw 2D bbox in blue
            x1,y1,x2,y2 = int(float(parts[4])), int(float(parts[5])), int(float(parts[6])), int(float(parts[7]))
            cv2.rectangle(img, (x1,y1), (x2,y2), (255,0,0), 1)

            # Draw 3D box in green
            try:
                pts = project_3d_box(P2, x, y, z, h, w, l, ry)
                draw_box(img, pts)
            except:
                pass

            # Label
            cv2.putText(img, f'{cls} {score:.2f}', (x1, y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)

    out_path = os.path.join(OUTPUT_DIR, frame_id + '.png')
    cv2.imencode('.png', img)[1].tofile(out_path)

print(f"Saved visualizations to {OUTPUT_DIR}")