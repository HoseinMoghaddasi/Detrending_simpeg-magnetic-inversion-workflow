"""
End-to-End 3D Magnetic Susceptibility Inversion & Aeromagnetic Regional Detrending (SimPEG)
==========================================================================================
Author: Hosein Moghaddasi — Principal Exploration Geophysicist | JK Geoscience Partners
ORCID:  0009-0008-0943-3407

Workflow Summary:
1. Ground magnetic data ingestion, smart column mapping, and QA/QC cleaning.
2. Daily station-specific IGRF computation (ppigrf) at exact sensor elevation.
3. Regional–residual decoupling anchored to a 20x20 km regional aeromagnetic grid
   (NaN-safe 500 m Gaussian low-pass filter + robust Huber plane fit masking the deposit).
4. Topography-conforming Octree (TreeMesh) construction with fine surface refinement.
5. Geologically transparent 3D scalar susceptibility inversion in SimPEG (choclo engine)
   using Sparse IRLS norms [0, 2, 2, 2], edge-station uncertainty inflation, and
   calibrated 3D distance weighting.
6. Interactive Jupyter QA/QC dashboard (Observed vs. Predicted, Normalized Misfit,
   Tikhonov curve, susceptibility histogram, and interactive PyVista 3D HTML viewer).
7. Automated export to ASCII (.dat) and ParaView / Leapfrog-ready VTU meshes (.vtu)
   with cell depths below topography.
"""

# =========================================================================
# 1. Configure CPU core utilization (prior to importing numerical packages)
# =========================================================================
import os
import gc

os.environ["OMP_NUM_THREADS"] = "16"
os.environ["MKL_NUM_THREADS"] = "16"
os.environ["NUMBA_NUM_THREADS"] = "16"
os.environ["OPENBLAS_NUM_THREADS"] = "16"

import numpy as np
import pandas as pd
from datetime import datetime
from pyproj import Transformer
import ppigrf
import harmonica as hm  # Standard library for reading Geosoft (.grd) grids
from sklearn.linear_model import HuberRegressor  # Robust regression for regional trend removal
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree, ConvexHull
from scipy.interpolate import NearestNDInterpolator, LinearNDInterpolator, griddata
from matplotlib.path import Path

import matplotlib.pyplot as plt
import matplotlib as mpl
from ipywidgets import widgets
from IPython.display import display, clear_output, IFrame
import pyvista as pv

from discretize import TreeMesh
from discretize.utils import mesh_builder_xyz, active_from_xyz
from simpeg.potential_fields import magnetics
from simpeg.utils import plot2Ddata
from simpeg import (
    maps,
    data,
    data_misfit,
    regularization,
    optimization,
    inverse_problem,
    inversion,
    directives,
)

gc.collect()

# =========================================================================
# 0. Project Configuration (Customize for your survey area)
# =========================================================================
GROUND_SURVEY_CSV = "ground_magnetic_survey.csv"   # Input ground survey CSV (X, Y, Z, TMI)
AEROMAG_GRID_FILE = "regional_aeromagnetic.grd"    # Regional Geosoft (.grd) aeromagnetic grid
UTM_EPSG = "EPSG:32640"                            # Local UTM CRS of ground survey
DEFAULT_SURVEY_DATE = datetime(2026, 5, 15)        # Fallback date if CSV has no date column
SENSOR_HEIGHT_OFFSET_M = 2.0                       # Magnetometer sensor height above ground (m)
MIN_ELEVATION_FILTER_M = None                      # Optional elevation floor (e.g., 1200.0) or None
REGIONAL_WINDOW_HALF_M = 10000.0                   # Half-width of regional window (20x20 km total)
REGIONAL_GRID_DX_M = 100.0                         # Regional aeromagnetic grid spacing (m)
GAUSSIAN_SIGMA_M = 500.0                           # Low-pass Gaussian filter sigma (m)
DEPOSIT_MASK_BUFFER_M = 500.0                      # Buffer around deposit excluded from trend fit (m)
ACTIVE_RADIUS_M = 180.0                            # Lateral active-cell radius around stations (m)
OUTPUT_RADIUS_M = 200.0                            # Lateral export radius around stations (m)
DEPTH_CORE_M = 800.0                               # Core depth below minimum topography (m)
OUTPUT_PREFIX = "Magnetic_3D_Inversion"            # Prefix for exported CSV, DAT, and VTU files


def nan_safe_gaussian_filter(arr, sigma):
    """Apply Gaussian smoothing without propagating NaNs across valid grid cells."""
    valid = np.isfinite(arr).astype(float)
    filled = np.where(np.isfinite(arr), arr, 0.0)
    num = gaussian_filter(filled, sigma=sigma)
    den = gaussian_filter(valid, sigma=sigma)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(den > 1e-6, num / den, np.nan)
    return out


# ==========================================================================
# 2. Load ground magnetic survey data and perform initial QA/QC cleaning
# ==========================================================================
file_name = GROUND_SURVEY_CSV
if not os.path.exists(file_name):
    alt_files = [f for f in os.listdir(".") if f.endswith(".csv")]
    if alt_files:
        file_name = alt_files[0]
        print(f"Alternative CSV selected: {file_name}")
    else:
        raise FileNotFoundError(f"Survey CSV '{file_name}' not found.")

try:
    df_raw = pd.read_csv(file_name, sep=None, engine="python", encoding="utf-8-sig")
except Exception:
    df_raw = pd.read_csv(file_name, sep=",", encoding="latin1")

df_raw.columns = (
    df_raw.columns.astype(str)
    .str.replace("\ufeff", "", regex=False)
    .str.strip(" '\"")
)
print("Identified columns:", list(df_raw.columns))

col_map = {}
for col in df_raw.columns:
    c_lower = col.lower().strip()
    if c_lower in ["x", "east", "easting", "utm_x", "utme", "lon", "longitude"]:
        col_map[col] = "X"
    elif c_lower in ["y", "north", "northing", "utm_y", "utmn", "lat", "latitude"]:
        col_map[col] = "Y"
    elif c_lower in ["z", "elev", "elevation", "topo", "height", "alt", "altitude"]:
        col_map[col] = "Z"
    elif c_lower in ["corrected", "tmi_corrected", "tmi_corr", "mag_corr", "diurnal_corr", "mag", "tmi", "f", "field"]:
        col_map[col] = "corrected"

df_raw.rename(columns=col_map, inplace=True)

df = df_raw.dropna(subset=["X", "Y", "Z", "corrected"]).copy()
for col in ["X", "Y", "Z", "corrected"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.dropna(subset=["X", "Y", "Z", "corrected"]).reset_index(drop=True)

df = df[(df["X"] > 100000.0) & (df["Y"] > 100000.0)].reset_index(drop=True)

if MIN_ELEVATION_FILTER_M is not None and (df["Z"] >= MIN_ELEVATION_FILTER_M).sum() > 50:
    df = df[df["Z"] >= MIN_ELEVATION_FILTER_M].reset_index(drop=True)

print(f"Total valid stations after cleaning: {len(df)}")

x = df["X"].values.astype(float)
y = df["Y"].values.astype(float)
z = df["Z"].values.astype(float)
corrected_field = df["corrected"].values.astype(float)

xmin, xmax = x.min(), x.max()
ymin, ymax = y.min(), y.max()
zmin, zmax = z.min(), z.max()
center_x = 0.5 * (xmin + xmax)
center_y = 0.5 * (ymin + ymax)

print(f"X Range: {xmin:.0f} to {xmax:.0f} (span: {xmax - xmin:.0f} m)")
print(f"Y Range: {ymin:.0f} to {ymax:.0f} (span: {ymax - ymin:.0f} m)")
print(f"Elevation Range: {zmin:.1f} to {zmax:.1f} m")

z_sensors = z + SENSOR_HEIGHT_OFFSET_M
receiver_locations = np.c_[x, y, z_sensors]

# ==========================================================================
# 3. Compute daily IGRF and decouple regional trend from aeromagnetic grid
# ==========================================================================
print("\n[Step 1] Computing IGRF and extracting aeromagnetic regional trend...")

transformer = Transformer.from_crs(UTM_EPSG, "EPSG:4326", always_xy=True)
trans_to_utm = Transformer.from_crs("EPSG:4326", UTM_EPSG, always_xy=True)
lon, lat = transformer.transform(x, y)
center_lon, center_lat = transformer.transform(center_x, center_y)

if "date" in df.columns:
    df["date_parsed"] = pd.to_datetime(df["date"], errors="coerce").fillna(DEFAULT_SURVEY_DATE)
elif "time" in df.columns:
    clean_time_str = df["time"].astype(str).str.replace("Time=", "", regex=False).str.strip()
    df["date_parsed"] = pd.to_datetime(clean_time_str, errors="coerce").fillna(DEFAULT_SURVEY_DATE)
else:
    df["date_parsed"] = DEFAULT_SURVEY_DATE

igrf_F = np.zeros(len(df), dtype=np.float64)
igrf_I = np.zeros(len(df), dtype=np.float64)
igrf_D = np.zeros(len(df), dtype=np.float64)

for u_day in df["date_parsed"].dt.date.unique():
    mask = (df["date_parsed"].dt.date == u_day).values
    day_dt = datetime.combine(u_day, datetime.min.time())
    be, bn, bu = ppigrf.igrf(lon[mask], lat[mask], z_sensors[mask] / 1000.0, day_dt)
    igrf_F[mask] = np.squeeze(np.sqrt(be**2 + bn**2 + bu**2))
    igrf_I[mask] = np.squeeze(np.rad2deg(np.arctan2(-bu, np.sqrt(be**2 + bn**2))))
    igrf_D[mask] = np.squeeze(np.rad2deg(np.arctan2(be, bn)))

# 3.1 Subtract exact IGRF from ground TMI
# Note: Verify that the regional aeromagnetic grid and ground TMI share a consistent
# IGRF datum before subtracting the regional intercept directly.
tmi_diff = corrected_field - igrf_F

# 3.2 Load regional aeromagnetic grid and clip 20x20 km window
if not os.path.exists(AEROMAG_GRID_FILE):
    raise FileNotFoundError(f"Regional aeromagnetic grid '{AEROMAG_GRID_FILE}' not found.")

print("   -> Loading regional aeromagnetic grid and extracting 20x20 km window...")
grid_aero = hm.load_oasis_montaj_grid(AEROMAG_GRID_FILE)
aero_lons = grid_aero.easting.values
aero_lats = grid_aero.northing.values
aero_z = grid_aero.values.squeeze()

buffer_deg = 0.15
idx_lon = np.where((aero_lons >= center_lon - buffer_deg) & (aero_lons <= center_lon + buffer_deg))[0]
idx_lat = np.where((aero_lats >= center_lat - buffer_deg) & (aero_lats <= center_lat + buffer_deg))[0]

sub_lons = aero_lons[idx_lon]
sub_lats = aero_lats[idx_lat]
sub_z = aero_z[np.ix_(idx_lat, idx_lon)]

mesh_lon, mesh_lat = np.meshgrid(sub_lons, sub_lats)
pts_utm_x, pts_utm_y = trans_to_utm.transform(mesh_lon.ravel(), mesh_lat.ravel())
pts_val = sub_z.ravel()

grid_aero_x = np.arange(center_x - REGIONAL_WINDOW_HALF_M, center_x + REGIONAL_WINDOW_HALF_M, REGIONAL_GRID_DX_M)
grid_aero_y = np.arange(center_y - REGIONAL_WINDOW_HALF_M, center_y + REGIONAL_WINDOW_HALF_M, REGIONAL_GRID_DX_M)
GX_aero, GY_aero = np.meshgrid(grid_aero_x, grid_aero_y)

valid_aero = ~np.isnan(pts_val)
raw_aero_utm = griddata(
    (pts_utm_x[valid_aero], pts_utm_y[valid_aero]),
    pts_val[valid_aero],
    (GX_aero, GY_aero),
    method="cubic",
)

# 3.3 Apply NaN-safe 500 m Gaussian low-pass filter
sigma_pixel = GAUSSIAN_SIGMA_M / REGIONAL_GRID_DX_M
smooth_aero_utm = nan_safe_gaussian_filter(raw_aero_utm, sigma=sigma_pixel)

# 3.4 Robust regional trend plane fit masking out the central deposit footprint
valid_smooth = ~np.isnan(smooth_aero_utm)
fit_X = GX_aero[valid_smooth]
fit_Y = GY_aero[valid_smooth]
fit_Z = smooth_aero_utm[valid_smooth]

outer_mask = (
    (fit_X < xmin - DEPOSIT_MASK_BUFFER_M) | (fit_X > xmax + DEPOSIT_MASK_BUFFER_M) |
    (fit_Y < ymin - DEPOSIT_MASK_BUFFER_M) | (fit_Y > ymax + DEPOSIT_MASK_BUFFER_M)
)

coords_for_fit = np.column_stack([fit_X[outer_mask].ravel(), fit_Y[outer_mask].ravel()])
values_for_fit = fit_Z[outer_mask].ravel()

trend_model = HuberRegressor().fit(coords_for_fit, values_for_fit)
A_trend, B_trend = trend_model.coef_
C_trend = trend_model.intercept_
print(f"Fitted regional trend: Trend = ({A_trend:.6f} * X) + ({B_trend:.6f} * Y) + ({C_trend:.2f})")

# 3.5 Subtract regional trend at each ground station
regional_trend_rx = trend_model.predict(np.c_[x, y])
anomaly_data = tmi_diff - regional_trend_rx
print(f"Residual anomaly range (ready for inversion): {anomaly_data.min():.2f} to {anomaly_data.max():.2f} nT")

# ==========================================================================
# 3.5. QA/QC Diagnostic Plots: IGRF Removal, Regional Trend & Residual
# ==========================================================================
grid_dx = 25.0
gx = np.arange(xmin, xmax + grid_dx, grid_dx)
gy = np.arange(ymin, ymax + grid_dx, grid_dx)
GX, GY = np.meshgrid(gx, gy)

hull = ConvexHull(np.c_[x, y])
hull_path = Path(np.c_[x, y][hull.vertices])
inside_data_mask = hull_path.contains_points(np.c_[GX.ravel(), GY.ravel()]).reshape(GX.shape)

plot_tmi_masked = np.where(inside_data_mask, griddata((x, y), tmi_diff, (GX, GY), method="linear"), np.nan)
plot_trend_masked = np.where(inside_data_mask, trend_model.predict(np.c_[GX.ravel(), GY.ravel()]).reshape(GX.shape), np.nan)
plot_pure_masked = np.where(inside_data_mask, griddata((x, y), anomaly_data, (GX, GY), method="linear"), np.nan)

fig_qc, axes_qc = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)

im0 = axes_qc[0, 0].pcolormesh(GX, GY, plot_tmi_masked, cmap="Spectral_r", shading="auto")
axes_qc[0, 0].set_title("(a) Ground TMI minus IGRF (Survey Area)")
plt.colorbar(im0, ax=axes_qc[0, 0], shrink=0.8)

im1 = axes_qc[0, 1].pcolormesh(GX_aero, GY_aero, smooth_aero_utm, cmap="Spectral_r", shading="auto")
axes_qc[0, 1].plot([xmin, xmax, xmax, xmin, xmin], [ymin, ymin, ymax, ymax, ymin], "k--", lw=2, label="Deposit Outline")
axes_qc[0, 1].set_title("(b) Aeromagnetic 20x20 km (500 m Low-Pass)")
axes_qc[0, 1].legend(loc="upper right")
plt.colorbar(im1, ax=axes_qc[0, 1], shrink=0.8)

im2 = axes_qc[1, 0].pcolormesh(GX, GY, plot_trend_masked, cmap="Spectral_r", shading="auto")
axes_qc[1, 0].set_title("(c) Fitted Regional Trend Plane over Deposit")
plt.colorbar(im2, ax=axes_qc[1, 0], shrink=0.8)

im3 = axes_qc[1, 1].pcolormesh(GX, GY, plot_pure_masked, cmap="Spectral_r", shading="auto")
axes_qc[1, 1].set_title("(d) Final Residual Anomaly (for 3D Inversion)")
plt.colorbar(im3, ax=axes_qc[1, 1], shrink=0.8)

for ax in axes_qc.flat:
    ax.set_xlabel("UTM X (m)")
    ax.set_ylabel("UTM Y (m)")
    ax.grid(True, linestyle=":", alpha=0.6)
plt.show()

df["IGRF_F"] = np.round(igrf_F, 2)
df["IGRF_I"] = np.round(igrf_I, 2)
df["IGRF_D"] = np.round(igrf_D, 2)
df["Regional_Trend"] = np.round(regional_trend_rx, 2)
df["pure_anomaly"] = np.round(anomaly_data, 2)
output_csv_igrf = f"{OUTPUT_PREFIX}_Detrended_Data.csv"
df.to_csv(output_csv_igrf, index=False)
print(f"Saved detrended survey data: '{output_csv_igrf}'")

# ==========================================================================
# 4. Survey setup, uncertainties, and Octree (TreeMesh) construction
# ==========================================================================
I_val, D_val, F_val = float(np.mean(igrf_I)), float(np.mean(igrf_D)), float(np.mean(igrf_F))

rx = magnetics.receivers.Point(receiver_locations, components=["tmi"])
source_field = magnetics.UniformBackgroundField(
    receiver_list=[rx], amplitude=F_val, inclination=I_val, declination=D_val
)
survey = magnetics.survey.Survey(source_field)

# Uncertainty floor + 3% relative error + 1.5x inflation on 5% perimeter edge stations
base_uncertainties = np.maximum(3.0, 0.03 * np.abs(anomaly_data))
bound_x_margin = 0.05 * (xmax - xmin)
bound_y_margin = 0.05 * (ymax - ymin)
is_edge_station = (
    (x < xmin + bound_x_margin) | (x > xmax - bound_x_margin) |
    (y < ymin + bound_y_margin) | (y > ymax - bound_y_margin)
)
uncertainties = base_uncertainties.copy()
uncertainties[is_edge_station] *= 1.5
data_object = data.Data(survey, dobs=anomaly_data, standard_deviation=uncertainties)

topo_xyz = np.c_[x, y, z]
h_base = [50.0, 20.0, 10.0]
pad_dist = np.ones((3, 2)) * 1500.0

mesh = mesh_builder_xyz(
    receiver_locations,
    h_base,
    padding_distance=pad_dist,
    depth_core=DEPTH_CORE_M,
    mesh_type="tree",
)
mesh.refine_surface(topo_xyz, padding_cells_by_level=[1, 20, 8], finalize=True)
print(f"Total generated TreeMesh cells: {mesh.n_cells}")

# ==========================================================================
# 5. Active subsurface cells and depth below topography
# ==========================================================================
active_topo = active_from_xyz(mesh, topo_xyz, grid_reference="N")
absolute_bottom_limit = zmin - DEPTH_CORE_M

all_centers = mesh.cell_centers
rx_tree_2d = cKDTree(receiver_locations[:, :2])
dist_to_rx, _ = rx_tree_2d.query(all_centers[:, :2])

active_cells = (
    active_topo
    & (mesh.cell_centers[:, 2] >= absolute_bottom_limit)
    & (dist_to_rx <= ACTIVE_RADIUS_M)
)
n_active = int(active_cells.sum())
print(f"Active subsurface cells: {n_active}")

model_map = maps.IdentityMap(nP=n_active)
dist_active = dist_to_rx[active_cells]

interp_linear = LinearNDInterpolator(topo_xyz[:, :2], topo_xyz[:, 2])
z_topo_at_cells = interp_linear(all_centers[:, 0], all_centers[:, 1])
nan_mask = np.isnan(z_topo_at_cells)
if nan_mask.any():
    interp_nearest = NearestNDInterpolator(topo_xyz[:, :2], topo_xyz[:, 2])
    z_topo_at_cells[nan_mask] = interp_nearest(all_centers[nan_mask, 0], all_centers[nan_mask, 1])

cell_depths_active = z_topo_at_cells[active_cells] - all_centers[active_cells, 2]

# ==========================================================================
# 6. Forward simulation, Sparse IRLS [0, 2, 2, 2] regularization & inversion
# ==========================================================================
simulation = magnetics.simulation.Simulation3DIntegral(
    survey=survey,
    mesh=mesh,
    chiMap=model_map,
    active_cells=active_cells,
    model_type="scalar",
    store_sensitivities="ram",
    sensitivity_dtype=np.float32,
    engine="choclo",
    numba_parallel=True,
)

dmis = data_misfit.L2DataMisfit(data=data_object, simulation=simulation)

reg = regularization.Sparse(
    mesh, active_cells=active_cells, mapping=model_map, reference_model=0.0
)
reg.norms = [0, 2, 2, 2]

# Calibrated 3D distance penalty (tune d0/power alongside sensitivity weights
# to avoid over-pushing anomalies downward on specific deposits)
dist_3d = np.sqrt(dist_active**2 + (cell_depths_active / 1.5) ** 2)
d0 = 150.0
distance_penalty = 1.0 + (dist_3d / d0) ** 2.0
reg.set_weights(distance_weights=distance_penalty)

opt = optimization.ProjectedGNCG(
    maxIter=50, cg_maxiter=15, lower=0.0, upper=np.inf, cg_atol=1e-3, cg_rtol=0.0
)
inv_prob = inverse_problem.BaseInvProblem(dmis, reg, opt)

update_IRLS = directives.UpdateIRLS(
    f_min_change=1e-3,
    max_irls_iterations=7,
    chifact_start=1.5,
    chifact_target=1.0,
    cooling_factor=2.0,
)
sensitivity_weights = directives.UpdateSensitivityWeights(every_iteration=False)
update_jacobi = directives.UpdatePreconditioner()
beta_est = directives.BetaEstimate_ByEig(beta0_ratio=30.0)
save_dict = directives.SaveOutputDictEveryIteration()

inv = inversion.BaseInversion(
    inv_prob,
    directiveList=[sensitivity_weights, beta_est, update_IRLS, update_jacobi, save_dict],
)

print("\n[Step 2] Running 3D magnetic inversion...")
starting_model = np.ones(n_active) * 1e-4
test_dpred = simulation.dpred(starting_model)
assert not np.isnan(test_dpred).any() and not np.isinf(test_dpred).any(), "Invalid forward response"

recovered_model = inv.run(starting_model)
print("Inversion completed successfully.")

# ==========================================================================
# 7. Export final model (.dat) and launch interactive QA/QC dashboard
# ==========================================================================
full_susceptibility = np.full(mesh.n_cells, np.nan)
full_susceptibility[active_cells] = recovered_model

df_grid = pd.DataFrame({
    "X": all_centers[:, 0],
    "Y": all_centers[:, 1],
    "Z": all_centers[:, 2],
    "C": full_susceptibility,
    "dist": dist_to_rx,
}).dropna(subset=["C"])
df_grid_clean = df_grid[df_grid["dist"] <= OUTPUT_RADIUS_M].drop(columns=["dist"]).reset_index(drop=True)
output_dat = f"{OUTPUT_PREFIX}_Final_Susceptibility.dat"
df_grid_clean.to_csv(output_dat, index=False, sep=" ", encoding="utf-8")

max_susc = float(np.nanmax(recovered_model))
if max_susc <= 0 or np.isnan(max_susc):
    max_susc = 1.0
print(f"Maximum recovered susceptibility: {max_susc:.4f} SI")


def plot_dobs_vs_dpred_iteration(iteration):
    if not hasattr(save_dict, "outDict") or iteration not in save_dict.outDict:
        return
    dpred = save_dict.outDict[iteration]["dpred"]
    data_array = np.c_[anomaly_data, dpred, (anomaly_data - dpred) / uncertainties]
    vmin, vmax = anomaly_data.min(), anomaly_data.max()
    fig = plt.figure(figsize=(15, 4))
    titles = ["Observed Data", f"Predicted Data (Iter {iteration})", f"Normalized Misfit (Iter {iteration})"]
    v_lims = [(vmin, vmax), (vmin, vmax), (-3, 3)]
    for ii in range(3):
        ax = fig.add_axes([0.33 * ii + 0.03, 0.11, 0.25, 0.84])
        plot2Ddata(receiver_locations[:, :2], data_array[:, ii], ax=ax, ncontour=30, clim=v_lims[ii], contourOpts={"cmap": "Spectral_r"})
        ax.set_title(titles[ii])
        if ii > 0:
            ax.set_yticklabels([])
        ax_cb = fig.add_axes([0.33 * ii + 0.28, 0.11, 0.012, 0.84])
        fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(*v_lims[ii]), cmap="Spectral_r"), cax=ax_cb)
    plt.show()


def plot_histogram_iteration(iteration, yscale="log"):
    if not hasattr(save_dict, "outDict") or iteration not in save_dict.outDict:
        return
    plt.figure(figsize=(8, 4))
    plt.hist(save_dict.outDict[iteration]["m"], bins=50, color="skyblue", edgecolor="black", alpha=0.8)
    plt.yscale(yscale)
    plt.xlabel("Susceptibility (SI)")
    plt.ylabel("Frequency")
    plt.title(f"Model Susceptibility Distribution (Iteration {iteration})")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.show()


def plot_tikhonov_iteration(iteration, scale="linear"):
    if not hasattr(save_dict, "outDict") or not save_dict.outDict:
        return
    iters = sorted(save_dict.outDict.keys())
    phi_d = [save_dict.outDict[k]["phi_d"] for k in iters]
    phi_m = [save_dict.outDict[k]["phi_m"] for k in iters]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    axs[0].plot(phi_m, phi_d, "k.-")
    if iteration in save_dict.outDict:
        axs[0].plot(save_dict.outDict[iteration]["phi_m"], save_dict.outDict[iteration]["phi_d"], "go", markersize=9)
    axs[0].set_xlabel(r"Model Misfit ($\phi_m$)")
    axs[0].set_ylabel(r"Data Misfit ($\phi_d$)")
    axs[0].set_title(r"Tikhonov Curve ($\phi_d$ vs $\phi_m$)")
    axs[1].plot(iters, phi_d, "k.-")
    if iteration in save_dict.outDict:
        axs[1].plot(iteration, save_dict.outDict[iteration]["phi_d"], "go", markersize=9)
    axs[1].set_xlabel("Iteration")
    axs[1].set_ylabel(r"Data Misfit ($\phi_d$)")
    axs[1].set_title("Convergence Curve")
    for ax in axs:
        ax.set_yscale(scale)
        ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()


def plot_3d_interactive_html(model_active, threshold=0.005):
    full_model = np.zeros(mesh.n_cells)
    full_model[active_cells] = model_active
    dataset = mesh.to_vtk(models={"susceptibility": full_model})
    dataset_core = dataset.clip_box(bounds=[xmin, xmax, ymin, ymax, absolute_bottom_limit, zmax], invert=False)
    dataset_core.set_active_scalars("susceptibility")
    threshed = dataset_core.threshold(threshold, scalars="susceptibility", invert=False)
    if threshed.n_cells == 0:
        print(f"No cells found above threshold {threshold}.")
        return None
    p = pv.Plotter(off_screen=True, window_size=[1024, 768])
    p.add_mesh(threshed, show_edges=False, cmap="Spectral_r", clim=[0, max_susc], scalar_bar_args=dict(title="Susceptibility (SI)"))
    p.add_axes()
    p.view_isometric()
    html_file = f"{OUTPUT_PREFIX}_3D_Interactive.html"
    p.export_html(html_file)
    p.close()
    return html_file


saved_iters = sorted(save_dict.outDict.keys()) if (hasattr(save_dict, "outDict") and save_dict.outDict) else [1]
min_iter, max_iter = saved_iters[0], saved_iters[-1]

out_tab1, out_tab2, out_tab3, out_tab4 = [widgets.Output() for _ in range(4)]
tab = widgets.Tab(children=[out_tab1, out_tab2, out_tab3, out_tab4])
for idx, label in enumerate(["Data Comparison", "Histogram", "Tikhonov", "3D Render"]):
    tab.set_title(idx, label)

with out_tab1:
    display(widgets.interactive(plot_dobs_vs_dpred_iteration, iteration=widgets.IntSlider(min=min_iter, max=max_iter, value=max_iter, description="Iteration:", continuous_update=False)))
with out_tab2:
    display(widgets.interactive(plot_histogram_iteration, iteration=widgets.IntSlider(min=min_iter, max=max_iter, value=max_iter, description="Iteration:", continuous_update=False), yscale=["linear", "log"]))
with out_tab3:
    display(widgets.interactive(plot_tikhonov_iteration, iteration=widgets.IntSlider(min=min_iter, max=max_iter, value=max_iter, description="Iteration:", continuous_update=False), scale=["linear", "log"]))

iter_slider_3d = widgets.IntSlider(min=min_iter, max=max_iter, value=max_iter, description="Iteration:")
thres_slider_3d = widgets.FloatSlider(min=0.0, max=max_susc, step=max(max_susc / 100.0, 1e-4), value=max_susc * 0.1, description="Threshold (SI):")
btn_run_3d = widgets.Button(description="Render 3D View", button_style="primary")


def on_btn_run_3d_clicked(_):
    with out_tab4:
        clear_output(wait=True)
        display(vbox_3d)
        iter_val = iter_slider_3d.value
        m_plot = save_dict.outDict[iter_val]["m"] if (hasattr(save_dict, "outDict") and iter_val in save_dict.outDict) else recovered_model
        html_file = plot_3d_interactive_html(m_plot, threshold=thres_slider_3d.value)
        if html_file:
            display(IFrame(html_file, width="100%", height="650px"))


btn_run_3d.on_click(on_btn_run_3d_clicked)
vbox_3d = widgets.VBox([iter_slider_3d, thres_slider_3d, btn_run_3d])
with out_tab4:
    display(vbox_3d)
display(tab)

# ==========================================================================
# 8. Select optimal iteration & export ParaView / Leapfrog-ready VTU files
# ==========================================================================
# Note: Always visually inspect IRLS iterations in the dashboard above;
# target phi_d = N/2 provides a baseline, while structural geological realism
# governs the final iteration choice (avoiding over-sparsification).
target_phi_d = len(anomaly_data) / 2.0
best_iter = max_iter
if hasattr(save_dict, "outDict") and save_dict.outDict:
    best_iter = min(save_dict.outDict.keys(), key=lambda k: abs(save_dict.outDict[k]["phi_d"] - target_phi_d))
    selected_model = save_dict.outDict[best_iter]["m"]
    out_iter_tag = f"AutoOptimal_Iter_{best_iter}"
else:
    selected_model = recovered_model
    out_iter_tag = f"Final_Iter_{max_iter}"

full_susc_iter = np.full(mesh.n_cells, np.nan)
full_susc_iter[active_cells] = selected_model

df_iter = pd.DataFrame({
    "X": all_centers[:, 0], "Y": all_centers[:, 1], "Z": all_centers[:, 2],
    "C": full_susc_iter, "dist": dist_to_rx,
}).dropna(subset=["C"])
df_iter = df_iter[df_iter["dist"] <= OUTPUT_RADIUS_M].drop(columns=["dist"]).reset_index(drop=True)
df_iter.to_csv(f"{OUTPUT_PREFIX}_{out_iter_tag}.dat", index=False, sep=" ", encoding="utf-8")

cell_data_dict = {
    "Cell_ID": np.arange(mesh.n_cells, dtype=np.int32),
    "X_center_m": mesh.cell_centers[:, 0],
    "Y_center_m": mesh.cell_centers[:, 1],
    "Z_center_m": mesh.cell_centers[:, 2],
    "Z_topo_m": z_topo_at_cells,
    "Depth_m": z_topo_at_cells - mesh.cell_centers[:, 2],
    "dx_m": mesh.h_gridded[:, 0],
    "dy_m": mesh.h_gridded[:, 1],
    "dz_m": mesh.h_gridded[:, 2],
    "Volume_m3": mesh.cell_volumes,
    "Susceptibility_SI": full_susc_iter,
    "Is_Active": active_cells.astype(np.int32),
}

vtu_mesh = mesh.to_vtk(models=cell_data_dict)
vtu_mesh.save(f"{OUTPUT_PREFIX}_{out_iter_tag}_FullMesh.vtu")
vtu_mesh.threshold(0.5, scalars="Is_Active").save(f"{OUTPUT_PREFIX}_{out_iter_tag}_ActiveOnly.vtu")
print(f"Saved VTU meshes for {out_iter_tag} (FullMesh & ActiveOnly).")
