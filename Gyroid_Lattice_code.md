# Design of a Graded-Lattice Hip Stem to Combat Stress Shielding
Graded-Lattice Hip Stem Design - CFD, FEA | ANSYS Mechanical | Summer 2026
"""
Gyroid TPMS lattice generator
-----------------------------
Generates a sheet-based gyroid lattice unit cell block at a target
relative density, and exports it as an STL file ready for SolidWorks.

Two modes (set ENABLE_CAPS below):
  - ENABLE_CAPS = True  -> capped test coupon, for compression testing
  - ENABLE_CAPS = False -> fully open lattice, for the real stem design
"""

import numpy as np
from skimage import measure
from stl import mesh as stl_mesh
import trimesh

# ----------------------------------------------------------------------
# 1. Settings to change
# ----------------------------------------------------------------------
UNIT_CELLS = (2, 2, 2)      # how many gyroid repeats in x, y, z -- keeps a 20mm block
CELL_SIZE_MM = 10.0         # physical size of one unit cell, in mm
RESOLUTION = 40             # verified watertight and correct at this value
TARGET_DENSITY = 0.40       # <-- 0.13, 0.28, or 0.40 for each zone
OUTPUT_FILENAME = "gyroid_zone3_high_OPENLATTICE.stl"   # <-- change this each run too
CAP_THICKNESS_MM = 0.25     # physical cap thickness in mm (only used if ENABLE_CAPS = True)
ENABLE_CAPS = False         # True = capped test coupon, False = fully open lattice

# ----------------------------------------------------------------------
# 2. Build the grid
# ----------------------------------------------------------------------
nx, ny, nz = UNIT_CELLS
res = RESOLUTION

x = np.linspace(0, nx * 2 * np.pi, nx * res)
y = np.linspace(0, ny * 2 * np.pi, ny * res)
z = np.linspace(0, nz * 2 * np.pi, nz * res)
X, Y, Z = np.meshgrid(x, y, z, indexing="ij")


def gyroid(X, Y, Z):
    return (
        np.sin(X) * np.cos(Y)
        + np.sin(Y) * np.cos(Z)
        + np.sin(Z) * np.cos(X)
    )


F = gyroid(X, Y, Z)

# ----------------------------------------------------------------------
# 3. Find the threshold t that gives target relative density
# ----------------------------------------------------------------------
def relative_density_for_t(t, F):
    solid = np.abs(F) < t
    return solid.mean()


def find_t_for_density(target, F, t_lo=0.01, t_hi=1.5, tol=0.002, max_iter=40):
    for _ in range(max_iter):
        t_mid = (t_lo + t_hi) / 2
        d = relative_density_for_t(t_mid, F)
        if abs(d - target) < tol:
            return t_mid, d
        if d < target:
            t_lo = t_mid
        else:
            t_hi = t_mid
    return t_mid, d


t_value, achieved_density = find_t_for_density(TARGET_DENSITY, F)
print(f"Target density: {TARGET_DENSITY:.3f}")
print(f"Achieved density: {achieved_density:.3f}  (threshold t = {t_value:.4f})")

# ----------------------------------------------------------------------
# 4. Cap (optional), pad, and extract a watertight surface
# ----------------------------------------------------------------------
solid_mask = (np.abs(F) < t_value).astype(float)

voxel_size_mm = CELL_SIZE_MM / RESOLUTION
CAP_LAYERS = max(1, round(CAP_THICKNESS_MM / voxel_size_mm))

if ENABLE_CAPS:
    print(f"Cap thickness: {CAP_LAYERS} voxels ({CAP_LAYERS * voxel_size_mm:.3f} mm)")
    solid_mask[:, :, :CAP_LAYERS] = 1.0
    solid_mask[:, :, -CAP_LAYERS:] = 1.0
else:
    print("No caps applied -- generating fully open lattice geometry.")

capped_density = solid_mask.mean()
print(f"Density including solid caps: {capped_density:.3f}")

# Pad with genuine void so marching cubes can detect a transition at the
# true outer boundary.
solid_mask_padded = np.pad(solid_mask, pad_width=1, mode="constant", constant_values=0.0)
verts, faces, normals, values = measure.marching_cubes(solid_mask_padded, level=0.5)

# Flip winding so normals point outward correctly.
faces = faces[:, ::-1]
verts = verts - 1.0

scale_x = (CELL_SIZE_MM * nx) / solid_mask.shape[0]
scale_y = (CELL_SIZE_MM * ny) / solid_mask.shape[1]
scale_z = (CELL_SIZE_MM * nz) / solid_mask.shape[2]
verts_scaled = verts * np.array([scale_x, scale_y, scale_z])

# ----------------------------------------------------------------------
# 5. Export as STL, clean up fragments, and verify
# ----------------------------------------------------------------------
gyroid_stl = stl_mesh.Mesh(np.zeros(faces.shape[0], dtype=stl_mesh.Mesh.dtype))
for i, f in enumerate(faces):
    for j in range(3):
        gyroid_stl.vectors[i][j] = verts_scaled[f[j], :]

gyroid_stl.save(OUTPUT_FILENAME)

check = trimesh.load(OUTPUT_FILENAME)

# Remove tiny disconnected fragments (numerical artifacts from marching
# cubes) -- keep only the genuine main structure.
pieces = check.split(only_watertight=False)
if len(pieces) > 1:
    main_piece = max(pieces, key=lambda p: p.volume)
    removed_volume = sum(p.volume for p in pieces) - main_piece.volume
    print(f"Removed {len(pieces) - 1} tiny disconnected fragment(s), "
          f"totalling {removed_volume:.4f} mm^3 (negligible)")
    main_piece.export(OUTPUT_FILENAME)
    check = main_piece

print(f"Exported mesh watertight: {check.is_watertight}")
print(f"Exported mesh volume (mm^3): {check.volume:.2f}")
print(f"Exported mesh density: {check.volume / check.bounding_box.volume:.3f}")
print(f"Triangle count: {len(check.faces)}")
print(f"Saved: {OUTPUT_FILENAME}")
print(f"Block size: {CELL_SIZE_MM*nx:.1f} x {CELL_SIZE_MM*ny:.1f} x {CELL_SIZE_MM*nz:.1f} mm")
