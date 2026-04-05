"""
src/inference.py
----------------
Everything after training in one file:
  1. Load checkpoint and run sliding-window inference on a scene
  2. NDWI flood mapping
  3. Road graph + blockage detection + Dijkstra routing
  4. GeoJSON export
  5. Uncertainty estimation (optional)

Run from ARES/ root:
    python src/inference.py --pre path/to/pre.png --post path/to/post.png

Or import and call run_scene() from notebook_demo.ipynb.
"""

import argparse
import json
import time
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
import config as cfg
from src.dataset import build_flood_mask_ndwi
from src.model import ARESModel, predict_with_uncertainty

try:
    import networkx as nx
    from skimage.morphology import skeletonize
    ROUTING_AVAILABLE = True
except ImportError:
    ROUTING_AVAILABLE = False
    print("[inference] networkx / skimage not installed — routing disabled.")


# ── Label names and colours ───────────────────────────────────────────────────
DAMAGE_LABELS = {0: "no-damage", 1: "minor-damage", 2: "major-damage", 3: "destroyed"}
DAMAGE_COLORS = {    # RGBA for GeoJSON
    0: [46,  204, 113, 180],
    1: [243, 156,  18, 180],
    2: [230, 126,  34, 200],
    3: [231,  76,  60, 220],
}
DAMAGE_HEIGHT = {0: 12.0, 1: 10.0, 2: 5.0, 3: 1.5}  # metres for 3D extrusion


# ── Image helpers ─────────────────────────────────────────────────────────────

def load_rgb(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def normalize_chip(chip, size):
    chip = cv2.resize(chip, (size, size)).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    chip = (chip - mean) / std
    return torch.from_numpy(chip.transpose(2, 0, 1)).float()


# ── Sliding-window inference ──────────────────────────────────────────────────

def sliding_window_predict(model, pre_img, post_img, device):
    """
    Splits a full scene into overlapping chips, runs the model on each,
    stitches predictions back with Gaussian blending (no seam artefacts).

    Returns dict: damage [H,W], flood [H,W], change [H,W], damage_prob [4,H,W]
    """
    model.eval()
    H, W     = pre_img.shape[:2]
    chip     = cfg.CHIP_SIZE
    stride   = chip - cfg.OVERLAP

    # Gaussian weight kernel for smooth stitching
    ax  = np.arange(chip) - chip // 2
    xx, yy = np.meshgrid(ax, ax)
    gk  = np.exp(-(xx**2 + yy**2) / (2 * (chip / 4) ** 2)).astype(np.float32)

    # Accumulators
    dmg_acc  = np.zeros((4, H, W), np.float32)
    fld_acc  = np.zeros((1, H, W), np.float32)
    chg_acc  = np.zeros((1, H, W), np.float32)
    wt_acc   = np.zeros((H, W),    np.float32)

    # Collect all chip positions
    positions = []
    y = 0
    while y + chip <= H:
        x = 0
        while x + chip <= W:
            positions.append((y, x))
            x += stride
        if W - chip > (x - stride):
            positions.append((y, W - chip))
        y += stride
    if H - chip > (y - stride):
        x = 0
        while x + chip <= W:
            positions.append((H - chip, x))
            x += stride
        positions.append((H - chip, W - chip))
    positions = list(set(positions))

    # Batch process chips
    batch_size = cfg.BATCH_SIZE
    for i in range(0, len(positions), batch_size):
        batch_pos = positions[i: i + batch_size]
        pre_batch  = torch.stack([normalize_chip(pre_img[r:r+chip, c:c+chip],  chip) for r, c in batch_pos]).to(device)
        post_batch = torch.stack([normalize_chip(post_img[r:r+chip, c:c+chip], chip) for r, c in batch_pos]).to(device)

        with torch.no_grad():
            out = model(pre_batch, post_batch)
            dmg_p = torch.softmax(out["damage"], 1).cpu().numpy()  # [B, 4, chip, chip]
            fld_p = torch.sigmoid(out["flood"]).cpu().numpy()
            chg_p = torch.sigmoid(out["change"]).cpu().numpy()

        for j, (r, c) in enumerate(batch_pos):
            dmg_acc[:,  r:r+chip, c:c+chip] += dmg_p[j] * gk
            fld_acc[:,  r:r+chip, c:c+chip] += fld_p[j] * gk
            chg_acc[:,  r:r+chip, c:c+chip] += chg_p[j] * gk
            wt_acc[     r:r+chip, c:c+chip] += gk

    wt = np.maximum(wt_acc, 1e-8)
    dmg_acc /= wt[np.newaxis]
    fld_acc /= wt[np.newaxis]
    chg_acc /= wt[np.newaxis]

    return {
        "damage":      dmg_acc.argmax(0).astype(np.uint8),   # [H, W]  0-3
        "damage_prob": dmg_acc,                               # [4, H, W]
        "flood":       (fld_acc[0] > 0.5).astype(np.uint8),  # [H, W]  binary
        "change":      (chg_acc[0] > 0.5).astype(np.uint8),  # [H, W]  binary
        "flood_prob":  fld_acc[0],
    }


# ── Road routing ──────────────────────────────────────────────────────────────

def build_road_graph(damage_mask, flood_mask):
    """
    Builds a NetworkX graph from inverse-damage (less-damaged = passable road pixels).
    Heavily damaged or flooded pixels become impassable (infinite weight edges).

    Returns (G, passable_mask) or (None, None) if routing not available.
    """
    if not ROUTING_AVAILABLE:
        return None, None

    # Passable pixels: damage < BLOCKAGE_MIN_CLASS AND not flooded
    passable = np.logical_and(
        damage_mask < cfg.BLOCKAGE_MIN_CLASS,
        flood_mask == 0,
    ).astype(np.uint8)

    # Skeletonize to get road centerline
    skeleton = skeletonize(passable.astype(bool)).astype(np.uint8)

    # Build graph from skeleton pixels
    G = nx.Graph()
    H, W = skeleton.shape
    ys, xs = np.where(skeleton > 0)

    # Add nodes
    for y, x in zip(ys, xs):
        G.add_node((y, x))

    # Add edges (8-connected neighbours)
    for y, x in zip(ys, xs):
        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:
                if dy == 0 and dx == 0:
                    continue
                ny, nx_ = y + dy, x + dx
                if 0 <= ny < H and 0 <= nx_ < W and skeleton[ny, nx_] > 0:
                    weight = np.sqrt(2) if (dy != 0 and dx != 0) else 1.0
                    G.add_edge((y, x), (ny, nx_), weight=weight)

    return G, passable


def find_route(G, start_px, end_px):
    """
    Find shortest path between two pixel coordinates using Dijkstra.
    Returns list of (row, col) pixel waypoints, or empty list if no path.
    """
    if G is None or G.number_of_nodes() == 0:
        return []

    # Snap start/end to nearest graph node
    nodes = list(G.nodes())
    def nearest(px):
        dists = [abs(n[0]-px[0]) + abs(n[1]-px[1]) for n in nodes]
        return nodes[np.argmin(dists)]

    s = nearest(start_px)
    e = nearest(end_px)

    try:
        path = nx.shortest_path(G, s, e, weight="weight")
        return path
    except nx.NetworkXNoPath:
        return []


# ── GeoJSON export ────────────────────────────────────────────────────────────

def mask_to_geojson_features(mask, class_ids, properties_fn):
    """
    Convert a segmentation mask to GeoJSON features.
    class_ids: list of integer class values to export.
    properties_fn: function(class_id) → dict of properties.
    """
    features = []
    for cls_id in class_ids:
        binary = (mask == cls_id).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) < 25:
                continue
            pts = cnt.squeeze()
            if pts.ndim < 2 or len(pts) < 3:
                continue
            coords = [[int(p[0]), int(p[1])] for p in pts]
            coords.append(coords[0])   # close polygon
            features.append({
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [coords]},
                "properties": properties_fn(cls_id),
            })
    return features


def export_geojson(results, route_pixels, scene_id, out_dir):
    """Export all predictions as GeoJSON files."""
    out_dir = Path(out_dir) / scene_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # Buildings (damage)
    building_feats = mask_to_geojson_features(
        results["damage"],
        class_ids=[0, 1, 2, 3],
        properties_fn=lambda cls: {
            "damage_level": cls,
            "damage_label": DAMAGE_LABELS[cls],
            "color":        DAMAGE_COLORS[cls],
            "height_m":     DAMAGE_HEIGHT[cls],
        },
    )
    _write_json(out_dir / "buildings.geojson", building_feats)

    # Flood zones
    flood_feats = mask_to_geojson_features(
        results["flood"],
        class_ids=[1],
        properties_fn=lambda _: {"type": "flood", "color": [52, 152, 219, 150]},
    )
    _write_json(out_dir / "flood_zones.geojson", flood_feats)

    # Route
    if route_pixels:
        sampled = route_pixels[::5]   # sample every 5th for smaller file
        coords  = [[int(c), int(r)] for r, c in sampled]
        route_feats = [{
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": coords},
            "properties": {"type": "emergency_route", "color": [39, 174, 96]},
        }]
        _write_json(out_dir / "route.geojson", route_feats)

    print(f"[export] GeoJSON files saved → {out_dir}/")
    return str(out_dir)


def _write_json(path, features):
    with open(path, "w") as f:
        json.dump({"type": "FeatureCollection", "features": features}, f)


# ── Damage report ─────────────────────────────────────────────────────────────

def make_report(results, scene_id):
    dmg   = results["damage"]
    total = dmg.size
    counts = {DAMAGE_LABELS[i]: int((dmg == i).sum()) for i in range(4)}
    pcts   = {k: round(v / total * 100, 2) for k, v in counts.items()}
    flood_px    = int(results["flood"].sum())
    flood_area  = round(flood_px * 0.25 / 1e6, 4)   # assume 0.5m pixels → km²
    return {
        "scene_id":       scene_id,
        "damage_counts":  counts,
        "damage_pct":     pcts,
        "flood_area_km2": flood_area,
        "change_pct":     round(results["change"].mean() * 100, 2),
    }


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_scene(
    pre_path,
    post_path,
    checkpoint   = None,
    compute_uncertainty = False,
    start_pixel  = None,   # (row, col) for route start
    end_pixel    = None,   # (row, col) for route end
):
    """
    Full inference pipeline for one scene pair.

    Args:
        pre_path    : path to pre-disaster PNG
        post_path   : path to post-disaster PNG
        checkpoint  : path to .ckpt file (or None for random weights demo)
        compute_uncertainty : run MC Dropout (slower, more useful)
        start_pixel : (row, col) for routing start
        end_pixel   : (row, col) for routing end

    Returns:
        results  : dict with damage/flood/change/uncertainty arrays
        report   : dict with statistics
        out_dir  : string path to exported GeoJSON folder
    """
    t0      = time.time()
    device  = "cuda" if torch.cuda.is_available() else "cpu"
    scene_id = Path(pre_path).name.replace("_pre_disaster.png", "")

    print(f"\n{'─'*50}")
    print(f"  Scene   : {scene_id}")
    print(f"  Device  : {device}")
    print(f"{'─'*50}")

    # ── Load images ────────────────────────────────────────────────────────
    print("[1/5] Loading images ...")
    pre_img  = load_rgb(pre_path)
    post_img = load_rgb(post_path)
    H, W     = pre_img.shape[:2]
    print(f"      Size: {H} × {W}")

    # ── Load model ─────────────────────────────────────────────────────────
    print("[2/5] Loading model ...")
    model = ARESModel().to(device)

    if checkpoint and Path(checkpoint).exists():
        ckpt = torch.load(checkpoint, map_location=device)
        sd   = ckpt.get("state_dict", ckpt)
        sd   = {k.replace("model.", ""): v for k, v in sd.items()}
        model.load_state_dict(sd, strict=False)
        print(f"      Checkpoint: {checkpoint}")
    else:
        print("      WARNING: No checkpoint — using random weights (demo only)")

    # ── DL inference ───────────────────────────────────────────────────────
    print("[3/5] Running inference ...")
    results = sliding_window_predict(model, pre_img, post_img, device)

    # Merge NDWI flood with DL flood (union is more complete)
    ndwi_flood           = build_flood_mask_ndwi(post_img)
    results["flood"]     = np.logical_or(results["flood"], ndwi_flood).astype(np.uint8)
    results["post_img"]  = post_img
    results["pre_img"]   = pre_img

    # Optional: uncertainty
    if compute_uncertainty:
        print("      Computing uncertainty (MC Dropout) ...")
        pre_t  = normalize_chip(pre_img,  cfg.CHIP_SIZE).unsqueeze(0)
        post_t = normalize_chip(post_img, cfg.CHIP_SIZE).unsqueeze(0)
        unc    = predict_with_uncertainty(model, pre_t, post_t, n_samples=15, device=device)
        results["uncertainty"] = unc["uncertainty"].squeeze().cpu().numpy()

    # ── Road routing ───────────────────────────────────────────────────────
    print("[4/5] Building road graph ...")
    route_pixels = []
    if ROUTING_AVAILABLE:
        G, _ = build_road_graph(results["damage"], results["flood"])
        if G and G.number_of_nodes() > 0:
            sp = start_pixel or (H // 4, W // 8)
            ep = end_pixel   or (3 * H // 4, 7 * W // 8)
            route_pixels = find_route(G, sp, ep)
            status = "CLEAR" if route_pixels else "NO PATH"
            print(f"      Route: {len(route_pixels)} waypoints — {status}")

    # ── Export ─────────────────────────────────────────────────────────────
    print("[5/5] Exporting GeoJSON ...")
    out_dir = export_geojson(results, route_pixels, scene_id, cfg.OUTPUT_DIR)

    # Save damage report
    report = make_report(results, scene_id)
    with open(Path(out_dir) / "damage_report.json", "w") as f:
        json.dump(report, f, indent=2)

    elapsed = time.time() - t0
    print(f"\n{'─'*50}")
    print(f"  Done in {elapsed:.1f}s")
    print(f"  Damage summary:")
    for label, pct in report["damage_pct"].items():
        bar = "█" * int(pct / 3)
        print(f"    {label:14s}: {pct:5.1f}%  {bar}")
    print(f"  Flooded area    : {report['flood_area_km2']:.3f} km²")
    print(f"  Outputs         : {out_dir}")
    print(f"{'─'*50}\n")

    return results, report, out_dir


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ARES Inference")
    parser.add_argument("--pre",        required=True, help="Pre-disaster image path")
    parser.add_argument("--post",       required=True, help="Post-disaster image path")
    parser.add_argument("--checkpoint", default=None,  help="Path to .ckpt file")
    parser.add_argument("--uncertainty", action="store_true",
                        help="Run MC Dropout uncertainty estimation")
    args = parser.parse_args()

    results, report, out_dir = run_scene(
        pre_path   = args.pre,
        post_path  = args.post,
        checkpoint = args.checkpoint or f"{cfg.CHECKPOINT_DIR}/{cfg.CHECKPOINT_NAME}",
        compute_uncertainty = args.uncertainty,
    )