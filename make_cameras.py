"""Step 1: photos -> camera positions + point cloud (uses COLMAP)."""
import os
import shutil
from pathlib import Path

import numpy as np
import pycolmap
from PIL import Image, ImageOps

PHOTOS = "photos_new"    # folder with your cup photos
MAX_SIDE = 1600      # shrink photos to this many pixels on the long side
MIN_POINTS = 40      # leave out photos that match fewer points than this

os.chdir(Path(__file__).resolve().parent)


def agreement(model, db_path):
    """Do the matches between two photos fit where COLMAP thinks those photos were taken?
    Returns the share of photo pairs that agree, and how many pairs were checked."""
    db = pycolmap.Database.open(db_path)
    images = [i for i in model.images.values() if i.has_pose]
    spots = {i.image_id: np.asarray(db.read_keypoints(i.image_id))[:, :2].astype(float) for i in images}
    good = checked = 0
    for n, a in enumerate(images):
        for b in images[n + 1:]:
            pair = np.asarray(db.read_two_view_geometry(a.image_id, b.image_id).inlier_matches)
            if len(pair) < 25:
                continue
            cam_a, cam_b = model.cameras[a.camera_id], model.cameras[b.camera_id]
            x = np.c_[np.asarray(cam_a.cam_from_img(spots[a.image_id][pair[:, 0]]))[:, :2], np.ones(len(pair))]
            y = np.c_[np.asarray(cam_b.cam_from_img(spots[b.image_id][pair[:, 1]]))[:, :2], np.ones(len(pair))]
            move = b.cam_from_world() * a.cam_from_world().inverse()
            t = move.translation / max(np.linalg.norm(move.translation), 1e-12)
            E = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ move.rotation.matrix()
            l1, l2 = x @ E.T, y @ E
            off = np.abs((y * l1).sum(1)) / np.sqrt((l1[:, :2] ** 2).sum(1) + (l2[:, :2] ** 2).sum(1) + 1e-12)
            good += (off * cam_a.mean_focal_length() < 6).mean() > 0.6
            checked += 1
    db.close()
    return good / max(checked, 1), checked


def main():
    work, ready = Path("work"), Path("scene")
    for folder in (work, ready):  # start clean each time (your photos are not touched)
        if folder.exists():
            shutil.rmtree(folder)
    small = work / "images"

    # 1. Fix phone rotation and shrink copies of the photos.
    #    Each phone lens gets its own folder, because each lens bends the picture differently.
    files = sorted(p for p in Path(PHOTOS).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if len(files) < 10:
        raise SystemExit(f"Found only {len(files)} JPG/PNG photos in '{PHOTOS}'.")
    for f in files:
        img = Image.open(f)
        lens = float(img.getexif().get_ifd(0x8769).get(37386, 0) or 0)
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((MAX_SIDE, MAX_SIDE))
        folder = small / f"lens_{lens:.2f}_{img.width}x{img.height}"
        folder.mkdir(parents=True, exist_ok=True)
        img.save(folder / f"{f.stem}.jpg", quality=95)
    print(f"1/4 Prepared {len(files)} photos", flush=True)

    # 2. Find distinctive spots in each photo (COLMAP's normal settings)
    db = work / "database.db"
    pycolmap.extract_features(db, small, camera_mode=pycolmap.CameraMode.PER_FOLDER)
    print("2/4 Found distinctive spots", flush=True)

    # 3. Match the spots between every pair of photos
    pycolmap.match_exhaustive(db)
    print("3/4 Matched the photos", flush=True)

    # 4. Work out where each photo was taken, and where the spots are in 3D
    (work / "models").mkdir()
    models = pycolmap.incremental_mapping(db, small, work / "models")
    if not models:
        raise SystemExit("COLMAP could not connect the photos.")
    best = max(models.values(), key=lambda m: m.num_reg_images())
    placed = best.num_reg_images()
    share, pairs = agreement(best, db)
    weak = [i for i in list(best.images.values()) if i.has_pose and i.num_points3D < MIN_POINTS]
    for image in weak:
        print("   leaving out a weakly matched photo:", Path(image.name).name)
        best.deregister_frame(image.frame_id)

    # Remove lens distortion and save everything for step 2
    chosen = work / "best"
    chosen.mkdir()
    best.write(chosen)
    best.export_PLY("point_cloud.ply")
    pycolmap.undistort_images(ready, chosen, small)
    print(f"4/4 Done. Placed {placed} of {len(files)} photos, using {placed - len(weak)}. "
          f"{best.num_points3D()} points, average error {best.compute_mean_reprojection_error():.2f} pixels")
    print(f"CHECK: {share:.0%} of {pairs} photo pairs agree with the camera positions")
    used = (placed - len(weak)) / len(files)
    if share < 0.8:
        print("NOT GOOD: many positions are probably wrong, so expect shards. Retake the photos.")
    elif used < 0.6:
        print("NOT GOOD: too many photos could not be placed. Retake them with more overlap and detail.")
    elif used < 0.8:
        print("PARTLY GOOD: you can run cup_3d.py, but parts of the cup may be missing")
    else:
        print("GOOD: go ahead and run cup_3d.py")


if __name__ == "__main__":
    main()
