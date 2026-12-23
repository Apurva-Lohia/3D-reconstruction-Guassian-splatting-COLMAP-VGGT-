import sys
import open3d as o3d

pcd = o3d.io.read_point_cloud(sys.argv[1])
print(f"{len(pcd.points):,} points")
o3d.visualization.draw_geometries([pcd], window_name=sys.argv[1], width=1280, height=800)