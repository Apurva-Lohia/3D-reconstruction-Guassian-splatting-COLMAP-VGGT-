import glob, os, sys
import numpy as np
import torch
from plyfile import PlyData, PlyElement

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vggt_repo"))
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images

# Usage: python vggt_room.py <photo folder> <number of photos> <output.ply>
photo_dir = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 32
out = sys.argv[3] if len(sys.argv) > 3 else "vggt.ply"

files = []
for ext in ("*.jpg", "*.jpeg", "*.png"):
    files += glob.glob(os.path.join(photo_dir, ext))
files = sorted(set(files))
if not files:
    sys.exit(f"No JPG/PNG photos found in {photo_dir}")

step = max(1, len(files) // n)
files = files[::step][:n]
print(f"Using {len(files)} photos (every {step}th)")

print("Loading VGGT (first run downloads ~5 GB)...")
model = VGGT.from_pretrained("facebook/VGGT-1B").to("cuda").eval()
images = load_and_preprocess_images(files).to("cuda")

print("Predicting 3D...")
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    pred = model(images)

pts = pred["world_points"][0].float().cpu().numpy().reshape(-1, 3)
conf = pred["world_points_conf"][0].float().cpu().numpy().reshape(-1)
cols = images.permute(0, 2, 3, 1).float().cpu().numpy().reshape(-1, 3)

keep = conf > np.percentile(conf, 50)           # keep the most confident half
pts, cols = pts[keep], cols[keep]
if len(pts) > 2_000_000:                         # same size as the Atlas export
    i = np.random.choice(len(pts), 2_000_000, replace=False)
    pts, cols = pts[i], cols[i]

rgb = (np.clip(cols, 0, 1) * 255).astype(np.uint8)
v = np.empty(len(pts), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"),
                              ("red", "u1"), ("green", "u1"), ("blue", "u1")])
v["x"], v["y"], v["z"] = pts.T
v["red"], v["green"], v["blue"] = rgb.T
PlyData([PlyElement.describe(v, "vertex")]).write(out)
print(f"Saved {out} with {len(pts):,} points")