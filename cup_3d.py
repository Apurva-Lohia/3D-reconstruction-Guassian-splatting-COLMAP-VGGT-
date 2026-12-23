"""Step 2: camera positions + point cloud -> a 3D cup made of Gaussian blobs.

Same loop as the flat cup: draw the blobs, compare with a photo, adjust, repeat.
What is new: blobs have depth, and every step uses a different photo.
"""
import math
import os
import time
from pathlib import Path

import numpy as np
import pycolmap
import torch
from PIL import Image
from torch.utils.checkpoint import checkpoint

# ---- Settings you can change ----
START_BLOBS = 4000
MAX_BLOBS = 10000
STEPS = 6000
PHOTO_WIDTH = 400         # photos are shrunk to this width for training
PIXELS_PER_STEP = 4096    # compare this many random pixels each step
CHUNK = 1024              # draw this many pixels at a time (lower = less GPU memory)
GROW_EVERY = 200          # add and remove blobs this often...
GROW_UNTIL = 3600         # ...until this step
GROW_SHARE = 0.12         # each time, split/clone the 12% that are struggling most
MIN_ALPHA = 0.02          # blobs fainter than this are removed
GIF_WIDTH = 360

os.chdir(Path(__file__).resolve().parent)
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("Running on:", torch.cuda.get_device_name(0) if dev == "cuda" else "CPU (very slow)")
if dev == "cuda":
    torch.cuda.set_per_process_memory_fraction(0.75)  # tidy up early instead of spilling into slow memory
torch.manual_seed(0)
rng = np.random.default_rng(0)


def tensor(x):
    return torch.tensor(np.asarray(x), dtype=torch.float32, device=dev)


# ---------- 1. Load the photos, camera positions and point cloud ----------
scene = pycolmap.Reconstruction("scene/sparse")
views = []
for image in sorted((i for i in scene.images.values() if i.has_pose), key=lambda i: i.name):
    photo = Image.open(Path("scene/images") / image.name).convert("RGB")
    cam = scene.cameras[image.camera_id]
    k = PHOTO_WIDTH / photo.width
    w, h = PHOTO_WIDTH, round(photo.height * k)
    pose = np.asarray(image.cam_from_world().matrix())
    views.append({
        "R": tensor(pose[:, :3]), "t": tensor(pose[:, 3]), "w": w, "h": h,
        "f": (cam.params[0] * k, cam.params[1] * k), "c": (cam.params[2] * k, cam.params[3] * k),
        "photo": tensor(np.asarray(photo.resize((w, h), Image.LANCZOS))) / 255,
    })
# Keep a few photos hidden from training, to test the cup from angles it has never seen
test_views = views[4::10]
train_views = [v for i, v in enumerate(views) if i % 10 != 4]

# Where the cameras are, and the point they all look towards (the cup)
eyes = np.stack([(-v["R"].T @ v["t"]).cpu().numpy() for v in views])
looks = np.stack([v["R"][2].cpu().numpy() for v in views])
lines = [np.eye(3) - np.outer(d, d) for d in looks]
middle = np.linalg.solve(sum(lines), sum(m @ e for m, e in zip(lines, eyes)))
radius = float(np.median(np.linalg.norm(eyes - middle, axis=1)))

points = np.array([p.xyz for p in scene.points3D.values()])
colours = np.array([p.color for p in scene.points3D.values()]) / 255
near = np.linalg.norm(points - middle, axis=1) < 4 * radius
points, colours = points[near], colours[near]
print(f"{len(train_views)} photos to learn from, {len(test_views)} hidden for testing, {len(points)} points")

# ---------- 2. Turn the points into blobs ----------
pick = rng.choice(len(points), START_BLOBS, replace=len(points) < START_BLOBS)
start = tensor(points[pick]) + torch.randn(START_BLOBS, 3, device=dev) * radius * 0.005
gap = torch.cdist(start, start).topk(4, largest=False).values[:, 1:].mean(1).clamp(radius * 0.004, radius * 0.1)
blobs = {
    "pos": start,                                                           # x, y and now z
    "size": torch.log(gap)[:, None].repeat(1, 3),                           # three widths, not two
    "turn": torch.nn.functional.normalize(torch.randn(START_BLOBS, 4, device=dev)),  # 3D rotation
    "color": torch.logit(tensor(colours[pick]).clamp(0.02, 0.98)),
    "alpha": torch.full((START_BLOBS,), -1.0, device=dev),
}
backdrop = torch.zeros(3, device=dev)  # colour shown where there are no blobs
SPEED = {"pos": 0.0006 * radius, "size": 0.01, "turn": 0.005, "color": 0.02, "alpha": 0.03}


def make_optimizer():
    groups = []
    for name, value in blobs.items():
        value.requires_grad_()
        groups.append({"params": [value], "lr": SPEED[name], "name": name})
    backdrop.requires_grad_()
    groups.append({"params": [backdrop], "lr": 0.01, "name": "backdrop"})
    return torch.optim.Adam(groups)


def rotation(q):
    w, x, y, z = torch.nn.functional.normalize(q).unbind(1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).view(-1, 3, 3)


# ---------- 3. Draw the blobs as seen from one camera ----------
def flatten(view):
    """Squash every 3D blob onto the flat photo, nearest blob first."""
    p = blobs["pos"] @ view["R"].T + view["t"]           # position as seen from this camera
    (fx, fy), (cx, cy) = view["f"], view["c"]
    z = p[:, 2]
    with torch.no_grad():
        safe = z.clamp(min=1e-6)
        reach = 3 * torch.exp(blobs["size"]).amax(1) * max(fx, fy) / safe
        px, py = fx * p[:, 0] / safe + cx, fy * p[:, 1] / safe + cy
        seen = ((z > 0.1 * radius) & (px > -reach) & (px < view["w"] + reach)
                & (py > -reach) & (py < view["h"] + reach))
        order = torch.nonzero(seen)[:, 0]
        order = order[z[order].argsort()]                # sort by depth
    p, z = p[order], z[order]
    centre = torch.stack([fx * p[:, 0] / z + cx, fy * p[:, 1] / z + cy], 1)
    # The shape of the blob in 3D, then the shape of its "shadow" on the photo
    axes = view["R"] @ rotation(blobs["turn"][order]) * torch.exp(blobs["size"][order])[:, None, :]
    zero = torch.zeros_like(z)
    lens = torch.stack([torch.stack([fx / z, zero, -fx * p[:, 0] / z ** 2], 1),
                        torch.stack([zero, fy / z, -fy * p[:, 1] / z ** 2], 1)], 1)
    half = lens @ axes
    shape = half @ half.transpose(1, 2)
    a, b, d = shape[:, 0, 0] + 0.3, shape[:, 0, 1], shape[:, 1, 1] + 0.3
    det = a * d - b * b
    return centre, d / det, -b / det, a / det, torch.sigmoid(blobs["alpha"][order]), torch.sigmoid(blobs["color"][order])


def paint(flat, xy):
    """Colour the chosen pixels by blending the blobs from front to back."""
    centre, ia, ib, id_, alpha, color = flat
    dx = xy[:, 0] - centre[:, 0, None]
    dy = xy[:, 1] - centre[:, 1, None]
    a = alpha[:, None] * torch.exp(-0.5 * (ia[:, None] * dx * dx + 2 * ib[:, None] * dx * dy + id_[:, None] * dy * dy))
    log_left = torch.cumsum(torch.log1p(-a.clamp(max=0.995)), 0)
    before = torch.cat([torch.zeros_like(log_left[:1]), log_left[:-1]])
    weight = a * torch.exp(before)
    return weight.T @ color + torch.exp(log_left[-1])[:, None] * torch.sigmoid(backdrop)


def paint_in_chunks(flat, xy):
    """Same result as paint(), but only keeps a small part in memory at once."""
    return torch.cat([checkpoint(paint, flat, part, use_reentrant=False) for part in xy.split(CHUNK)])


@torch.no_grad()
def full_picture(view):
    yy, xx = torch.meshgrid(torch.arange(view["h"], device=dev) + 0.5,
                            torch.arange(view["w"], device=dev) + 0.5, indexing="ij")
    xy = torch.stack([xx.flatten(), yy.flatten()], 1)
    flat = flatten(view)
    return torch.cat([paint(flat, part) for part in xy.split(CHUNK)]).view(view["h"], view["w"], 3).clamp(0, 1)


# ---------- 4. Split, clone and remove blobs (same idea as cup_grow.py) ----------
@torch.no_grad()
def grow_and_prune(struggle):
    global blobs
    n = len(struggle)
    width = torch.exp(blobs["size"]).amax(1)
    keep = (torch.sigmoid(blobs["alpha"]) > MIN_ALPHA) & (width < radius)
    room = max(0, MAX_BLOBS - int(keep.sum()))
    grow = torch.zeros(n, dtype=torch.bool, device=dev)
    grow[struggle.masked_fill(~keep, -1).topk(min(room, math.ceil(n * GROW_SHARE))).indices] = True
    grow &= keep
    big = width > 0.01 * radius
    parent = torch.repeat_interleave(torch.arange(n, device=dev), keep.long() + grow.long())
    new = {k: v.detach()[parent].clone() for k, v in blobs.items()}
    nudge = torch.randn_like(new["pos"]) * torch.exp(new["size"])
    nudge = (rotation(new["turn"]) @ nudge[:, :, None])[:, :, 0]
    split, clone = (grow & big)[parent], (grow & ~big)[parent]
    new["pos"][split] += 0.7 * nudge[split]
    new["size"][split] -= math.log(1.6)
    new["pos"][clone] += 0.2 * nudge[clone]
    blobs = new


# ---------- 5. A camera that circles the cup, for the GIFs ----------
up = -np.stack([v["R"][1].cpu().numpy() for v in views]).mean(0)
up /= np.linalg.norm(up)
height = float(np.median((eyes - middle) @ up))
side = np.cross(up, eyes[0] - middle)
side /= np.linalg.norm(side)
front = np.cross(side, up)
flat_distance = math.sqrt(max(radius ** 2 - height ** 2, (0.5 * radius) ** 2))


def circling_camera(turn):
    angle = 2 * math.pi * turn
    eye = middle + up * height + flat_distance * (math.cos(angle) * front + math.sin(angle) * side)
    z = (middle - eye) / np.linalg.norm(middle - eye)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    v, k = views[0], GIF_WIDTH / views[0]["w"]
    h = round(v["h"] * k)
    return {"R": tensor(R), "t": tensor(-R @ eye), "w": GIF_WIDTH, "h": h,
            "f": (v["f"][0] * k, v["f"][1] * k), "c": (GIF_WIDTH / 2, h / 2)}


def to_image(picture):
    return Image.fromarray((picture * 255).byte().cpu().numpy())


def save_gif(name, frames, times):
    frames[0].save(name, save_all=True, append_images=frames[1:], duration=times, loop=0)


def save_ply(name):
    """Save in the standard splat format, so viewers such as Brush can open it."""
    b = {k: v.detach().cpu().numpy() for k, v in blobs.items()}
    n = len(b["pos"])
    colour = (1 / (1 + np.exp(-b["color"])) - 0.5) / 0.28209479177387814
    turn = b["turn"] / np.linalg.norm(b["turn"], axis=1, keepdims=True)
    data = np.concatenate([b["pos"], np.zeros((n, 3)), colour, b["alpha"][:, None], b["size"], turn], 1)
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
             "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    head = f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n"
    head += "".join(f"property float {x}\n" for x in names) + "end_header\n"
    Path(name).write_bytes(head.encode() + data.astype("<f4").tobytes())


# ---------- 6. Training: draw, compare, adjust, repeat ----------
opt = make_optimizer()
struggle = torch.zeros(START_BLOBS, device=dev)
frames, times, recent, began = [], [], [], time.time()
film_steps = {round(STEPS * (i / 119) ** 2) for i in range(120)}  # more frames early on

for step in range(STEPS + 1):
    if step in film_steps:
        frames.append(to_image(full_picture(circling_camera(len(frames) / 60))))
        times.append(100)
    for group in opt.param_groups:
        if group["name"] == "pos":
            group["lr"] = SPEED["pos"] * 0.05 ** (step / STEPS)      # smaller moves towards the end
    view = train_views[int(rng.integers(len(train_views)))]           # a random photo
    n = PIXELS_PER_STEP
    col, row = torch.randint(view["w"], (n,), device=dev), torch.randint(view["h"], (n,), device=dev)
    drawn = paint_in_chunks(flatten(view), torch.stack([col + 0.5, row + 0.5], 1))            # draw
    loss = (drawn - view["photo"][row, col]).abs().mean()                         # compare
    opt.zero_grad()
    loss.backward()
    struggle += blobs["pos"].grad.norm(dim=1)
    opt.step()                                                                    # adjust
    recent.append(loss.item())
    if step and step % GROW_EVERY == 0:
        if step <= GROW_UNTIL:
            grow_and_prune(struggle)
            opt = make_optimizer()
            struggle = torch.zeros(len(blobs["pos"]), device=dev)
        print(f"step {step}/{STEPS}: {len(blobs['pos'])} blobs, difference {np.mean(recent):.4f}, "
              f"{time.time() - began:.0f}s"
              + (f", peak GPU memory {torch.cuda.max_memory_reserved() / 1e9:.1f} GB" if dev == "cuda" else ""), flush=True)
        recent = []

# ---------- 7. Save the results ----------
times[-1] = 2000
save_gif("cup_3d_training.gif", frames, times)
save_gif("cup_3d_spin.gif", [to_image(full_picture(circling_camera(i / 72))) for i in range(72)], 70)
save_ply("cup_3d.ply")
if test_views:
    gaps, pairs = [], []
    for v in test_views:
        picture = full_picture(v)
        gaps.append((picture - v["photo"]).abs().mean().item())
        pairs.append(torch.cat([v["photo"], picture], 0))
    tall = max(p.shape[0] for p in pairs)
    pairs = [torch.nn.functional.pad(p, (0, 0, 0, 0, 0, tall - p.shape[0])) for p in pairs]
    to_image(torch.cat(pairs, 1)).save("cup_3d_test.jpg", quality=92)
    print(f"Difference on photos it never saw: {np.mean(gaps):.4f}")
print("Saved cup_3d_training.gif, cup_3d_spin.gif, cup_3d.ply and cup_3d_test.jpg")
