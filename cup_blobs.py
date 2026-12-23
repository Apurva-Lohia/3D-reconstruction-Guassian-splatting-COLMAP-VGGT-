import math
import os

import numpy as np
import torch
from PIL import Image, ImageOps

# ---- Settings you can change ----
PHOTO = "cup.jpg"
BLOBS = 1000
STEPS = 1000
SIZE = 192  # picture is SIZE x SIZE pixels
SLOW = 1.0  # GIF speed: 2.0 is twice as slow, 0.5 is twice as fast

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # look for the photo next to this file
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("Running on:", torch.cuda.get_device_name(0) if dev == "cuda" else "CPU (slow)")

# Load the photo, fix phone rotation, crop the middle to a small square
photo = ImageOps.exif_transpose(Image.open(PHOTO)).convert("RGB")
photo = ImageOps.fit(photo, (SIZE, SIZE))
target = torch.tensor(np.array(photo), dtype=torch.float32, device=dev) / 255

# 1. Random blobs: each has a position, size, rotation, colour and opacity
torch.manual_seed(0)
pos = torch.rand(BLOBS, 2, device=dev).requires_grad_()
size = torch.full((BLOBS, 2), math.log(0.03), device=dev).requires_grad_()
angle = (torch.rand(BLOBS, device=dev) * math.pi).requires_grad_()
color = torch.randn(BLOBS, 3, device=dev).requires_grad_()
alpha = torch.zeros(BLOBS, device=dev).requires_grad_()

axis = (torch.arange(SIZE, device=dev) + 0.5) / SIZE
yy, xx = torch.meshgrid(axis, axis, indexing="ij")


# 2. Render: draw all the blobs as one picture
def draw():
    dx = xx[None] - pos[:, 0, None, None]
    dy = yy[None] - pos[:, 1, None, None]
    c, s = torch.cos(angle)[:, None, None], torch.sin(angle)[:, None, None]
    sx, sy = torch.exp(size[:, 0, None, None]), torch.exp(size[:, 1, None, None])
    u, v = (c * dx + s * dy) / sx, (-s * dx + c * dy) / sy
    a = torch.sigmoid(alpha)[:, None, None] * torch.exp(-0.5 * (u * u + v * v))
    a = a.clamp(max=0.999)
    log_left = torch.cumsum(torch.log(1 - a), 0)  # how much shows through after each blob
    before = torch.cat([torch.zeros_like(log_left[:1]), log_left[:-1]])
    weight = a * torch.exp(before)
    return torch.einsum("nhw,nc->hwc", weight, torch.sigmoid(color))


opt = torch.optim.Adam([
    {"params": [pos], "lr": 0.002},
    {"params": [size, angle], "lr": 0.02},
    {"params": [color, alpha], "lr": 0.05},
])


# Most of the change happens early, so save more pictures there and show them for longer.
# Returns how long to show this step in milliseconds, or 0 to skip it.
def show_for(step):
    if step == 0:
        return 2000  # hold on the random blobs
    if step == STEPS:
        return 3000  # hold on the finished cup
    if step <= 60:
        return 150
    if step <= 200:
        return 100 if step % 2 == 0 else 0
    return 80 if step % 10 == 0 else 0


frames, times = [], []
for step in range(STEPS + 1):
    picture = draw()
    loss = ((picture - target) ** 2).mean()  # 3. Compare with the real photo
    if show_for(step):
        img = (picture.detach().clamp(0, 1) * 255).byte().cpu().numpy()
        frames.append(Image.fromarray(img).resize((480, 480)))
        times.append(int(show_for(step) * SLOW))
    if step % 100 == 0:
        print(f"step {step}: difference from photo = {loss.item():.5f}")
    opt.zero_grad()
    loss.backward()
    opt.step()  # 4. Nudge every blob, then repeat

frames[0].save("cup_blobs.gif", save_all=True, append_images=frames[1:],
               duration=times, loop=0)
print(f"Saved cup_blobs.gif ({sum(times) / 1000:.0f} seconds long)")
