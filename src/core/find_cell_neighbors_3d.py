# Import

import numpy as np
import pandas as pd
from itertools import product
from typing import Tuple, Set, List, Dict, Any, Optional
from tqdm import tqdm
from skimage.measure import regionprops
import skimage.measure
sk_label = skimage.measure.label
from scipy.ndimage import label, generate_binary_structure, binary_erosion, distance_transform_edt, find_objects
from scipy.spatial.distance import pdist
from scipy.ndimage import binary_dilation
import cv2
import csv
import sqlite3
import os
import pickle
import traceback
import math
import zarr

try:
    import anndata as ad
    ANNDATA_AVAILABLE = True
except ImportError:
    ANNDATA_AVAILABLE = False
    print("Warning: AnnData not available. Install with: pip install anndata")

# Source code functions

## Cell surface precomputation

def get_bounding_boxes_3d(mask_3d: np.ndarray, unique_ids: set) -> dict:
    z, y, x = np.nonzero(mask_3d)
    cell_ids = mask_3d[z, y, x]
    df = pd.DataFrame({'cell_id': cell_ids, 'z': z, 'y': y, 'x': x})
    bbox = {}
    grouped = df.groupby('cell_id')
    for cell_id, group in grouped:
        if cell_id == 0:
            continue
        minz, maxz = group['z'].min(), group['z'].max() + 1
        miny, maxy = group['y'].min(), group['y'].max() + 1
        minx, maxx = group['x'].min(), group['x'].max() + 1
        bbox[cell_id] = (slice(minz, maxz), slice(miny, maxy), slice(minx, maxx))
    return bbox

def global_surface_26n(mask_3d: np.ndarray) -> np.ndarray:
    print("Computing global surface mask...")
    
    structure = generate_binary_structure(3, 3)  # 26-connectivity
    binary_mask = (mask_3d > 0).astype(bool)
    eroded = binary_erosion(binary_mask, structure=structure)
    global_surface = binary_mask & ~eroded
    
    print(f"Global surface mask computed: {global_surface.sum()} surface voxels")
    return global_surface

def all_cell_bboxes(mask_3d: np.ndarray) -> Dict[int, Tuple[slice, slice, slice]]:
    print("Computing bounding boxes for all cells...")
    
    unique_ids = set(np.unique(mask_3d))
    unique_ids.discard(0)
    
    bboxes = get_bounding_boxes_3d(mask_3d, unique_ids)
    
    print(f"Bounding boxes computed for {len(bboxes)} cells")
    return bboxes

def compute_halo_bboxes(
    mask_shape: Tuple[int, int, int],
    all_bboxes: Dict[int, Tuple[slice, slice, slice]],
    max_distance_um: float,
    voxel_size_um: tuple
) -> Dict[int, Tuple[slice, slice, slice]]:
    # Pad each cell's bbox by ceil(max_distance_um / voxel) per axis, clipped to the volume,
    # so every voxel within max_distance_um of the cell lies inside its padded box.
    pads = [math.ceil(max_distance_um / v) for v in voxel_size_um]
    halo = {}
    for cid, bbox in all_bboxes.items():
        halo[cid] = tuple(
            slice(max(0, sl.start - pad), min(dim, sl.stop + pad))
            for sl, pad, dim in zip(bbox, pads, mask_shape)
        )
    return halo

def precompute_global_surface_and_halo_bboxes(
    mask_3d: np.ndarray, 
    max_distance_um: float,
    voxel_size_um: tuple
) -> Tuple[np.ndarray, Dict[int, Tuple[slice, slice, slice]]]:
    print("Pre-computing global surface and halo-extended bounding boxes...")
    
    global_surface = global_surface_26n(mask_3d)
    
    all_bboxes = all_cell_bboxes(mask_3d)
    
    print("Pre-computing halo-extended bounding boxes...")
    all_bboxes_with_halo = compute_halo_bboxes(mask_3d.shape, all_bboxes, max_distance_um, voxel_size_um)
    
    print(f"Pre-computed halo-extended bounding boxes for {len(all_bboxes_with_halo)} cells")
    print(f"Using only halo-extended bboxes for all operations")
    
    return global_surface, all_bboxes_with_halo, all_bboxes

## Surface-based neighbor identification

def find_touching_neighbors_direct_adjacency(mask_3d: np.ndarray, all_bboxes: dict, n_jobs: int = 1) -> set:
    import numpy as np
    from tqdm import tqdm

    print("Finding touching neighbors...")

    labels = mask_3d
    z_dim, y_dim, x_dim = labels.shape

    touching_pairs: set = set()

    # Helper function: add pairs from two same-shaped arrays
    def add_pairs(a: np.ndarray, b: np.ndarray) -> None:
        diff_mask = (a != b)
        if not diff_mask.any():
            return
        a_nz = a[diff_mask]
        b_nz = b[diff_mask]

        nz_mask = (a_nz != 0) & (b_nz != 0)
        if not nz_mask.any():
            return
        a_nz = a_nz[nz_mask]
        b_nz = b_nz[nz_mask]

        minv = np.minimum(a_nz, b_nz)
        maxv = np.maximum(a_nz, b_nz)
        touching_pairs.update(zip(minv.astype(np.int64).tolist(), maxv.astype(np.int64).tolist()))

    # Z-axis face adjacency: compare slice z with z+1
    for z in tqdm(range(z_dim - 1), desc="6-conn touching: Z faces", ncols=100):
        a = labels[z + 1, :, :]
        b = labels[z, :, :]
        add_pairs(a, b)

    # Y-axis face adjacency: within each z-slice, compare row y with y+1
    for z in tqdm(range(z_dim), desc="6-conn touching: Y faces", ncols=100):
        s = labels[z]
        a = s[1:, :]
        b = s[:-1, :]
        add_pairs(a, b)

    # X-axis face adjacency: within each z-slice, compare col x with x+1
    for z in tqdm(range(z_dim), desc="6-conn touching: X faces", ncols=100):
        s = labels[z]
        a = s[:, 1:]
        b = s[:, :-1]
        add_pairs(a, b)

    print(f"Identified {len(touching_pairs)} touching neighbor pairs.")
    return touching_pairs

def find_all_neighbors_by_surface_distance_3d(
    mask_3d: np.ndarray,
    metadata_df: pd.DataFrame,
    max_distance_um: float = 0.5,
    voxel_size_um: tuple = (0.56, 0.28, 0.28),
    cell_id: str = 'CellID',
    cell_type: str = 'phenotype',
    n_jobs: int = 1
) -> pd.DataFrame:
    # Same neighbor definition as build_cell_graph_database_3d (face-adjacent touching
    # pairs + EDT-shell near-neighbors), returned as a DataFrame without a database.
    cells_df = _cells_from_metadata(metadata_df, cell_id, cell_type)
    cell_type_map = dict(zip(cells_df['cell_id'], cells_df['cell_type']))

    print("Step 1: Finding touching cells...")
    touching_pairs = find_touching_neighbors_direct_adjacency(mask_3d, None, n_jobs)
    rows = [
        {
            'cell_id_a': a,
            'cell_id_b': b,
            'cell_type_a': cell_type_map.get(a, 'Unknown'),
            'cell_type_b': cell_type_map.get(b, 'Unknown'),
            'surface_distance_um': 0.0,
            'neighbor_type': 'touching',
        }
        for a, b in sorted(touching_pairs)
    ]
    print(f"Found {len(rows)} touching neighbor pairs")

    if max_distance_um > 0.0:
        print(f"Step 2: Finding additional neighbors within {max_distance_um} μm...")
        halo = compute_halo_bboxes(mask_3d.shape, all_cell_bboxes(mask_3d), max_distance_um, voxel_size_um)
        rows += find_near_neighbors_by_surface_dilation_3d(
            mask_3d, cells_df['cell_id'].tolist(), voxel_size_um, max_distance_um, cells_df,
            halo, exclude_pairs=touching_pairs, n_jobs=n_jobs
        )
    else:
        print("Returning only touching cells (max_distance_um = 0.0)")

    return pd.DataFrame(rows, columns=[
        'cell_id_a', 'cell_id_b', 'cell_type_a', 'cell_type_b', 'surface_distance_um', 'neighbor_type'
    ])

## Surface-to-surface distance computation

def _near_neighbors_in_dilated_shell(
    mask_3d: np.ndarray,
    cell_a_id: int,
    crop_slice: Tuple[slice, slice, slice],
    voxel_size_um: tuple,
    max_distance_um: float
) -> List[Tuple[int, int, float]]:
    # Shape-preserving dilation of cell A by max_distance_um:
    #   D(p) = min_{q in cell A} ||p - q||   (EDT from cell A, physical units)
    #   shell = {p : 0 < D(p) <= max_distance_um}
    # Every labelled cell with at least one voxel in the shell is a neighbour of A,
    # and its surface distance is the minimum D over its voxels in the shell.
    # crop_slice is A's bbox padded by ceil(max_distance_um / voxel) per axis, so the
    # whole shell lies inside the crop and the cropped EDT is exact there.
    mask_crop = np.asarray(mask_3d[crop_slice])
    cell_a = (mask_crop == cell_a_id)
    if not cell_a.any():
        return []

    dist = distance_transform_edt(~cell_a, sampling=voxel_size_um)
    shell = (dist <= max_distance_um) & ~cell_a & (mask_crop != 0)
    if not shell.any():
        return []

    labels_in_shell = mask_crop[shell]
    dists_in_shell = dist[shell]
    neighbor_ids, inverse = np.unique(labels_in_shell, return_inverse=True)
    min_dists = np.full(neighbor_ids.shape, np.inf)
    np.minimum.at(min_dists, inverse, dists_in_shell)

    return [(int(cell_a_id), int(b), float(d)) for b, d in zip(neighbor_ids, min_dists)]

def find_near_neighbors_by_surface_dilation_3d(
    mask_3d: np.ndarray,
    cell_ids: List[int],
    voxel_size_um: tuple,
    max_distance_um: float,
    cells_df: pd.DataFrame,
    all_bboxes_with_halo: Dict[int, Tuple[slice, slice, slice]],
    exclude_pairs: Optional[Set[Tuple[int, int]]] = None,
    n_jobs: int = 1
) -> List[Dict[str, Any]]:
    from joblib import Parallel, delayed

    exclude_pairs = exclude_pairs or set()
    source_ids = [int(c) for c in cell_ids if int(c) in all_bboxes_with_halo]
    print(f"Dilating {len(source_ids)} cells by {max_distance_um} μm (EDT, shape-preserving)...")

    pbar = tqdm(source_ids, desc="EDT dilation of each cell surface",
                unit="cells", ncols=100, leave=True, mininterval=0.1, maxinterval=1.0)
    task = lambda a: _near_neighbors_in_dilated_shell(
        mask_3d, a, all_bboxes_with_halo[a], voxel_size_um, max_distance_um)

    if n_jobs == 1:
        per_cell = [task(a) for a in pbar]
    else:
        print(f"Using {n_jobs} parallel jobs...")
        per_cell = Parallel(n_jobs=n_jobs)(
            delayed(_near_neighbors_in_dilated_shell)(
                mask_3d, a, all_bboxes_with_halo[a], voxel_size_um, max_distance_um)
            for a in pbar
        )

    # Each pair is seen from both sides (A's shell reaches B and B's reaches A).
    # The two EDT minima agree up to discretisation; keep the smaller one.
    # Only keep edges between cells that are nodes (present in the metadata).
    valid_ids = set(int(c) for c in cell_ids)
    best: Dict[Tuple[int, int], float] = {}
    for cell_results in per_cell:
        for a, b, d in cell_results:
            key = (min(a, b), max(a, b))
            if b not in valid_ids or key in exclude_pairs:
                continue
            if d < best.get(key, np.inf):
                best[key] = d

    cell_type_map = dict(zip(cells_df['cell_id'], cells_df['cell_type']))
    results = [
        {
            'cell_id_a': a,
            'cell_id_b': b,
            'cell_type_a': cell_type_map.get(a, 'Unknown'),
            'cell_type_b': cell_type_map.get(b, 'Unknown'),
            'surface_distance_um': d,
            'neighbor_type': 'near',
        }
        for (a, b), d in sorted(best.items())
    ]

    print(f"Found {len(results)} near-neighbor pairs within {max_distance_um} μm")
    return results

## Graph database

def create_graph_database(db_path: str = 'cell_neighbor_pair_graph.db') -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute("DROP TABLE IF EXISTS neighbors")
    cursor.execute("DROP TABLE IF EXISTS cells")
    
    # Cell (Node) table
    cursor.execute("""
    CREATE TABLE cells (
        cell_id INTEGER PRIMARY KEY,
        cell_type TEXT
    )
    """)
    
    # Neighbor (Edge) table
    cursor.execute("""
    CREATE TABLE neighbors (
        pair_id INTEGER PRIMARY KEY,
        cell_id_a INTEGER,
        cell_id_b INTEGER,
        cell_type_a TEXT,
        cell_type_b TEXT,
        neighbor_type TEXT,
        FOREIGN KEY(cell_id_a) REFERENCES cells(cell_id),
        FOREIGN KEY(cell_id_b) REFERENCES cells(cell_id),
        UNIQUE(cell_id_a, cell_id_b)
    )
    """)
    
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_cells_cell_type ON cells(cell_type)")
    
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_neighbors_cell_a ON neighbors(cell_id_a)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_neighbors_cell_b ON neighbors(cell_id_b)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_neighbors_cell_types ON neighbors(cell_type_a, cell_type_b)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_neighbors_unique_pair ON neighbors(cell_id_a, cell_id_b)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_neighbors_neighbor_type ON neighbors(neighbor_type)")
    
    conn.commit()
    return conn


def renumber_neighbors_pair_ids_sequential(conn: sqlite3.Connection) -> None:
    df = pd.read_sql_query(
        "SELECT cell_id_a, cell_id_b, cell_type_a, cell_type_b, neighbor_type FROM neighbors ORDER BY pair_id",
        conn,
    )
    if len(df) == 0:
        return
    rows = list(
        zip(
            range(1, len(df) + 1),
            df["cell_id_a"].astype(int),
            df["cell_id_b"].astype(int),
            df["cell_type_a"],
            df["cell_type_b"],
            df["neighbor_type"],
        )
    )
    cursor = conn.cursor()
    cursor.execute("DELETE FROM neighbors")
    cursor.executemany(
        "INSERT INTO neighbors (pair_id, cell_id_a, cell_id_b, cell_type_a, cell_type_b, neighbor_type) VALUES (?,?,?,?,?,?)",
        rows,
    )
    conn.commit()
    print(f"Renumbered neighbors.pair_id to contiguous 1..{len(df)}")

def _cells_from_metadata(metadata_df: pd.DataFrame, cell_id: str, cell_type: str,
                         extra_cols: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    # Select the user-named ID / type columns and rename them to cell_id / cell_type.
    extra_cols = extra_cols or {}
    source_cols = [cell_id, cell_type] + list(extra_cols)
    missing_cols = [col for col in source_cols if col not in metadata_df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns in metadata: {missing_cols}. "
            f"Available columns: {list(metadata_df.columns)}"
        )

    cells_data = metadata_df[source_cols].copy()
    cells_data.columns = ['cell_id', 'cell_type'] + list(extra_cols.values())

    # Rows without a cell ID (e.g. a trailing blank/summary row in the CSV) cannot be
    # matched to a mask label; drop them and store IDs as integers like the mask labels.
    missing_id = cells_data['cell_id'].isna()
    if missing_id.any():
        print(f"Warning: dropping {int(missing_id.sum())} metadata row(s) with no '{cell_id}' value")
        cells_data = cells_data[~missing_id]
    try:
        cells_data['cell_id'] = cells_data['cell_id'].astype(np.int64)
    except (ValueError, TypeError):
        raise ValueError(
            f"Column '{cell_id}' must hold the integer labels used in the segmentation mask; "
            f"got values like {cells_data['cell_id'].head(3).tolist()}"
        )
    return cells_data

def populate_cells_table(conn: sqlite3.Connection, metadata_df: pd.DataFrame, 
                        cell_id: str = 'CellID', 
                        cell_type: str = 'phenotype',
                        centroid_x: Optional[str] = None,
                        centroid_y: Optional[str] = None, 
                        centroid_z: Optional[str] = None) -> None:
    # Centroid columns are stored only when given (the centroid-sphere graph needs them;
    # the surface-based graph does not).
    extra = {}
    for src, dst in ((centroid_x, 'centroid_x'), (centroid_y, 'centroid_y'), (centroid_z, 'centroid_z')):
        if src is not None:
            extra[src] = dst
    cells_data = _cells_from_metadata(metadata_df, cell_id, cell_type, extra)

    cells_data.to_sql('cells', conn, if_exists='replace', index=False)
    print(f"Populated cells table with {len(cells_data)} cells (columns: {', '.join(cells_data.columns)})")

def get_cells_dataframe(conn: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql_query("SELECT * FROM cells", conn)

def query_cell_type_pairs(conn: sqlite3.Connection, cell_type_a: str, cell_type_b: str) -> pd.DataFrame:
    query = f"""
    SELECT pair_id, cell_id_a, cell_id_b, cell_type_a, cell_type_b, neighbor_type
    FROM neighbors
    WHERE (cell_type_a = '{cell_type_a}' AND cell_type_b = '{cell_type_b}')
       OR (cell_type_a = '{cell_type_b}' AND cell_type_b = '{cell_type_a}')
    ORDER BY pair_id
    """
    
    return pd.read_sql_query(query, conn)

def export_graph_tables(conn: sqlite3.Connection, cells_file: str = 'cells_node_table.csv', 
                       neighbors_file: str = 'neighbors_edge_table.csv') -> None:
    df_cells = pd.read_sql_query("SELECT * FROM cells", conn)
    df_cells.to_csv(cells_file, index=False)
    print(f"Cells table saved as '{cells_file}'")

    df_neighbors = pd.read_sql_query("SELECT * FROM neighbors ORDER BY pair_id", conn)
    df_neighbors.to_csv(neighbors_file, index=False)
    print(f"Neighbors table saved as '{neighbors_file}'")

def export_to_anndata(conn: sqlite3.Connection, output_file: str = 'cell_neighbor_graph.h5ad') -> Optional[ad.AnnData]:
    if not ANNDATA_AVAILABLE:
        print("Error: AnnData not available. Install with: pip install anndata")
        return None
    try:
        from scipy.sparse import coo_matrix, csr_matrix

        df_cells = pd.read_sql_query("SELECT * FROM cells", conn)
        df_cells["cell_id"] = df_cells["cell_id"].astype(str)
        df_cells.set_index("cell_id", inplace=True)

        df_neighbors = pd.read_sql_query("SELECT * FROM neighbors ORDER BY pair_id", conn)

        n_cells = len(df_cells)
        cell_id_to_idx = {str(cid): idx for idx, cid in enumerate(df_cells.index)}

        if len(df_neighbors) == 0:
            sparse_adjacency = csr_matrix((n_cells, n_cells), dtype=int)
        else:
            a = df_neighbors["cell_id_a"].astype(str).map(cell_id_to_idx)
            b = df_neighbors["cell_id_b"].astype(str).map(cell_id_to_idx)
            valid = a.notna() & b.notna()
            idx_a = a[valid].to_numpy(dtype=np.int32)
            idx_b = b[valid].to_numpy(dtype=np.int32)
            if len(idx_a) == 0:
                sparse_adjacency = csr_matrix((n_cells, n_cells), dtype=int)
            else:
                rows = np.concatenate([idx_a, idx_b])
                cols = np.concatenate([idx_b, idx_a])
                data = np.ones(len(rows), dtype=np.int8)
                sparse_adjacency = coo_matrix(
                    (data, (rows, cols)), shape=(n_cells, n_cells)
                ).tocsr()

        adata = ad.AnnData(
            X=sparse_adjacency,
            obs=df_cells,
            var=df_cells.copy(),
            obsp={'spatial_connectivities': sparse_adjacency}
        )

        adata.uns['neighbor_graph_info'] = {
            'total_cells': n_cells,
            'total_neighbor_pairs': len(df_neighbors),
            'graph_type': 'undirected',
            'distance_threshold_um': 'defined_during_construction',
            'construction_method': 'surface_distance_based'
        }

        adata.uns["neighbor_pairs"] = df_neighbors.reset_index(drop=True).copy()

        adata.write(output_file)
        print(f"AnnData object saved to '{output_file}'")
        print(f"  - {n_cells} cells")
        print(f"  - {len(df_neighbors)} neighbor pairs")
        print(f"  - Adjacency matrix shape: {sparse_adjacency.shape}")
        return adata
    except Exception as e:
        print(
            f"Warning: AnnData export failed (non-fatal; SQLite/CSV/pickle outputs are unchanged): {e}"
        )
        traceback.print_exc()
        return None

def get_anndata_from_database(conn: sqlite3.Connection) -> Optional[ad.AnnData]:
    if not ANNDATA_AVAILABLE:
        print("Error: AnnData not available. Install with: pip install anndata")
        return None

    from scipy.sparse import coo_matrix, csr_matrix

    df_cells = pd.read_sql_query("SELECT * FROM cells", conn)
    df_cells["cell_id"] = df_cells["cell_id"].astype(str)
    df_cells.set_index("cell_id", inplace=True)

    df_neighbors = pd.read_sql_query("SELECT * FROM neighbors ORDER BY pair_id", conn)

    n_cells = len(df_cells)
    cell_id_to_idx = {str(cid): idx for idx, cid in enumerate(df_cells.index)}

    if len(df_neighbors) == 0:
        sparse_adjacency = csr_matrix((n_cells, n_cells), dtype=int)
    else:
        a = df_neighbors["cell_id_a"].astype(str).map(cell_id_to_idx)
        b = df_neighbors["cell_id_b"].astype(str).map(cell_id_to_idx)
        valid = a.notna() & b.notna()
        idx_a = a[valid].to_numpy(dtype=np.int32)
        idx_b = b[valid].to_numpy(dtype=np.int32)
        if len(idx_a) == 0:
            sparse_adjacency = csr_matrix((n_cells, n_cells), dtype=int)
        else:
            rows = np.concatenate([idx_a, idx_b])
            cols = np.concatenate([idx_b, idx_a])
            data = np.ones(len(rows), dtype=np.int8)
            sparse_adjacency = coo_matrix(
                (data, (rows, cols)), shape=(n_cells, n_cells)
            ).tocsr()

    adata = ad.AnnData(
        X=sparse_adjacency,
        obs=df_cells,
        var=df_cells.copy(),
        obsp={'spatial_connectivities': sparse_adjacency}
    )

    adata.uns['neighbor_graph_info'] = {
        'total_cells': n_cells,
        'total_neighbor_pairs': len(df_neighbors),
        'graph_type': 'undirected',
        'construction_method': 'surface_distance_based'
    }

    adata.uns["neighbor_pairs"] = df_neighbors.reset_index(drop=True).copy()

    return adata

def save_edges_to_pickle(all_edges: Set[Tuple[int, int]], filepath: str = "all_edges.pkl") -> None:
    with open(filepath, "wb") as f:
        pickle.dump(all_edges, f)
    print(f"Edges saved to pickle file: {filepath}")

def load_edges_from_pickle(filepath: str = "all_edges.pkl") -> Set[Tuple[int, int]]:
    with open(filepath, "rb") as f:
        edges = pickle.load(f)
    print(f"Loaded {len(edges)} edges from pickle file: {filepath}")
    return edges

def save_neighbor_pairs_to_pickle(neighbor_pairs: List[Dict[str, Any]], filepath: str = "neighbor_pairs.pkl") -> None:
    with open(filepath, "wb") as f:
        pickle.dump(neighbor_pairs, f)
    print(f"Neighbor pairs saved to pickle file: {filepath}")

def load_neighbor_pairs_from_pickle(filepath: str = "neighbor_pairs.pkl") -> List[Dict[str, Any]]:
    with open(filepath, "rb") as f:
        pairs = pickle.load(f)
    print(f"Loaded {len(pairs)} neighbor pairs from pickle file: {filepath}")
    return pairs

def save_surfaces_to_pickle(surfaces: Dict[int, np.ndarray], filepath: str = "cell_surfaces.pkl") -> None:
    with open(filepath, "wb") as f:
        pickle.dump(surfaces, f)
    print(f"Cell surfaces saved to pickle file: {filepath}")

def load_surfaces_from_pickle(filepath: str = "cell_surfaces.pkl") -> Dict[int, np.ndarray]:
    with open(filepath, "rb") as f:
        surfaces = pickle.load(f)
    print(f"Loaded surfaces for {len(surfaces)} cells from pickle file: {filepath}")
    return surfaces

def save_graph_state_to_pickle(
    surfaces: Dict[int, np.ndarray],
    neighbor_pairs: List[Dict[str, Any]],
    metadata_df: pd.DataFrame,
    parameters: Dict[str, Any],
    filepath: str = "graph_state.pkl"
) -> None:
    graph_state = {
        'surfaces': surfaces,
        'neighbor_pairs': neighbor_pairs,
        'metadata_df': metadata_df,
        'parameters': parameters,
        'timestamp': pd.Timestamp.now()
    }
    
    with open(filepath, "wb") as f:
        pickle.dump(graph_state, f)
    print(f"Complete graph state saved to pickle file: {filepath}")
    print(f"  - {len(surfaces)} cell surfaces")
    print(f"  - {len(neighbor_pairs)} neighbor pairs")
    print(f"  - {len(metadata_df)} cells in metadata")

def load_graph_state_from_pickle(filepath: str = "graph_state.pkl") -> Dict[str, Any]:
    with open(filepath, "rb") as f:
        graph_state = pickle.load(f)
    
    print(f"Loaded complete graph state from pickle file: {filepath}")
    print(f"  - {len(graph_state['surfaces'])} cell surfaces")
    print(f"  - {len(graph_state['neighbor_pairs'])} neighbor pairs")
    print(f"  - {len(graph_state['metadata_df'])} cells in metadata")
    print(f"  - Saved on: {graph_state['timestamp']}")
    
    return graph_state

def export_to_duckdb(conn: sqlite3.Connection, output_file: str = 'cell_neighbor_graph.duckdb') -> None:
    try:
        import duckdb
    except ImportError:
        print("Error: DuckDB not available. Install with: pip install duckdb")
        return

    duckdb_conn = None
    try:
        print(f"Exporting cell neighbor graph to DuckDB: {output_file}")

        df_cells = pd.read_sql_query("SELECT * FROM cells", conn)
        print(f"  - {len(df_cells)} cells (nodes)")

        df_neighbors = pd.read_sql_query("SELECT * FROM neighbors ORDER BY pair_id", conn)
        print(f"  - {len(df_neighbors)} neighbor pairs (edges)")

        duckdb_conn = duckdb.connect(output_file)
        for stmt in (
            "DROP VIEW IF EXISTS cell_connectivity",
            "DROP VIEW IF EXISTS cell_type_interactions",
            "DROP VIEW IF EXISTS spatial_analysis",
            "DROP TABLE IF EXISTS neighbors",
            "DROP TABLE IF EXISTS cells",
            "DROP TABLE IF EXISTS metadata",
        ):
            duckdb_conn.execute(stmt)

        duckdb_conn.execute("""
            CREATE TABLE cells (
                cell_id INTEGER PRIMARY KEY,
                cell_type VARCHAR
            )
        """)

        df_cells = df_cells[['cell_id', 'cell_type']]
        duckdb_conn.register("df_cells", df_cells)
        duckdb_conn.execute("INSERT INTO cells SELECT * FROM df_cells")
        duckdb_conn.execute("""
            CREATE TABLE neighbors (
                pair_id INTEGER PRIMARY KEY,
                cell_id_a INTEGER,
                cell_id_b INTEGER,
                cell_type_a VARCHAR,
                cell_type_b VARCHAR,
                neighbor_type VARCHAR,
                FOREIGN KEY (cell_id_a) REFERENCES cells(cell_id),
                FOREIGN KEY (cell_id_b) REFERENCES cells(cell_id)
            )
        """)

        duckdb_conn.register("df_neighbors", df_neighbors)
        duckdb_conn.execute("INSERT INTO neighbors SELECT * FROM df_neighbors")
        print("Creating analytical views for graph queries...")

        duckdb_conn.execute("""
            CREATE VIEW cell_connectivity AS
            SELECT 
                c.cell_id,
                c.cell_type,
                COUNT(n1.cell_id_b) + COUNT(n2.cell_id_a) as total_neighbors,
                COUNT(DISTINCT n1.cell_id_b) + COUNT(DISTINCT n2.cell_id_a) as unique_neighbors
            FROM cells c
            LEFT JOIN neighbors n1 ON c.cell_id = n1.cell_id_a
            LEFT JOIN neighbors n2 ON c.cell_id = n2.cell_id_b
            GROUP BY c.cell_id, c.cell_type
        """)

        duckdb_conn.execute("""
            CREATE VIEW cell_type_interactions AS
            SELECT 
                cell_type_a,
                cell_type_b,
                COUNT(*) as interaction_count,
                COUNT(*) * 100.0 / (SELECT COUNT(*) FROM neighbors) as percentage
            FROM neighbors
            GROUP BY cell_type_a, cell_type_b
            ORDER BY interaction_count DESC
        """)

        duckdb_conn.execute("""
            CREATE TABLE metadata (
                key VARCHAR,
                value VARCHAR
            )
        """)

        metadata = [
            ('total_cells', str(len(df_cells))),
            ('total_edges', str(len(df_neighbors))),
            ('unique_cell_types', str(df_cells['cell_type'].nunique())),
            ('export_timestamp', pd.Timestamp.now().isoformat()),
            ('database_type', 'cell_neighbor_graph'),
            ('format', 'duckdb')
        ]

        for key, value in metadata:
            duckdb_conn.execute("INSERT INTO metadata VALUES (?, ?)", [key, value])

        print(f"DuckDB export completed: {output_file}")
        print(f"  - {len(df_cells)} cells (nodes)")
        print(f"  - {len(df_neighbors)} neighbor pairs (edges)")
        print(f"  - Analytical views created for graph analysis")
        print(f"  - Metadata table populated")

        print("\nExample DuckDB queries:")
        print("1. Cell connectivity: SELECT * FROM cell_connectivity ORDER BY total_neighbors DESC LIMIT 10")
        print("2. Cell type interactions: SELECT * FROM cell_type_interactions")
        print("3. Touching vs near pairs: SELECT neighbor_type, COUNT(*) FROM neighbors GROUP BY neighbor_type")
        print("4. Graph statistics: SELECT * FROM metadata")
    except Exception as e:
        print(
            f"Warning: DuckDB export failed (non-fatal; SQLite/CSV/pickle outputs are unchanged): {e}"
        )
        traceback.print_exc()
    finally:
        if duckdb_conn is not None:
            try:
                duckdb_conn.close()
            except Exception:
                pass

def get_graph_statistics(conn: sqlite3.Connection) -> Dict[str, Any]:
    # Count nodes (cells)
    df_cells = pd.read_sql_query("SELECT COUNT(*) as cell_count FROM cells", conn)
    cell_count = df_cells.iloc[0]['cell_count']
    
    # Count edges (neighbors)
    df_edges = pd.read_sql_query("SELECT COUNT(*) as edge_count FROM neighbors", conn)
    edge_count = df_edges.iloc[0]['edge_count']
    
    # Count unique cell types
    df_cell_types = pd.read_sql_query("SELECT DISTINCT cell_type FROM cells", conn)
    cell_type_count = len(df_cell_types)
    
    # Get cell type distribution
    df_cell_type_dist = pd.read_sql_query(
        "SELECT cell_type, COUNT(*) as count FROM cells GROUP BY cell_type",
        conn
    )
    
    # Get neighbor pair statistics by cell type combinations
    df_neighbor_types = pd.read_sql_query("""
        SELECT cell_type_a, cell_type_b, COUNT(*) as pair_count 
        FROM neighbors 
        GROUP BY cell_type_a, cell_type_b 
        ORDER BY pair_count DESC
    """, conn)
    
    return {
        'total_cells': cell_count,
        'total_edges': edge_count,
        'unique_cell_types': cell_type_count,
        'cell_type_distribution': df_cell_type_dist.to_dict('records'),
        'neighbor_type_pairs': df_neighbor_types.to_dict('records')
    }

def build_cell_graph_database_3d(
    mask_3d: np.ndarray,
    metadata_df: pd.DataFrame,
    max_distance_um: float = 0.5,
    voxel_size_um: tuple = (0.56, 0.28, 0.28),
    db_path: str = 'cell_neighbor_pair_graph.db',
    cell_id: str = 'CellID',
    cell_type: str = 'phenotype',
    n_jobs: int = 1,
    save_surfaces_pickle: str = None,
    load_surfaces_pickle: str = None,
    save_graph_state_pickle: str = None
) -> sqlite3.Connection:
    from joblib import Parallel, delayed
    
    print(f"Building cell neighbor graph – use bounding box optimization")
    print(f"Max distance threshold: {max_distance_um} μm")
    print(f"Near-neighbors: EDT dilation of each cell by {max_distance_um} μm within its bbox + halo")
    
    conn = create_graph_database(db_path)
    populate_cells_table(conn, metadata_df, cell_id=cell_id, cell_type=cell_type)
    
    cells_df = get_cells_dataframe(conn)
    cell_ids = cells_df['cell_id'].values.tolist()
    
    if load_surfaces_pickle and os.path.exists(load_surfaces_pickle):
        print(f"Loading pre-computed global surface from: {load_surfaces_pickle}")
        global_surface = load_surfaces_from_pickle(load_surfaces_pickle)
        all_bboxes = all_cell_bboxes(mask_3d)
        all_bboxes_with_halo = compute_halo_bboxes(mask_3d.shape, all_bboxes, max_distance_um, voxel_size_um)
    else:
        print("Pre-computing global surface and halo-extended bounding boxes...")
        global_surface, all_bboxes_with_halo, all_bboxes = precompute_global_surface_and_halo_bboxes(mask_3d, max_distance_um, voxel_size_um)
    
    
    # Hybrid approach: touching cells + near-neighbors
    print("Hybrid approach: touching cells (6-connectivity) + near-neighbors...")
    
    print("Step 1: Finding touching cells...")
    touching_pairs = find_touching_neighbors_direct_adjacency(mask_3d, all_bboxes, n_jobs)
    touching_neighbor_data = []
    cell_type_map = dict(zip(cells_df['cell_id'], cells_df['cell_type']))
    
    for cell_a_id, cell_b_id in touching_pairs:
        cell_a_type = cell_type_map.get(cell_a_id, 'Unknown')
        cell_b_type = cell_type_map.get(cell_b_id, 'Unknown')
        
        touching_neighbor_data.append({
            'cell_id_a': cell_a_id,
            'cell_id_b': cell_b_id,
            'cell_type_a': cell_a_type,
            'cell_type_b': cell_b_type,
            'neighbor_type': 'touching'
        })
    
    touching_count = len(touching_neighbor_data)
    print(f"Found {touching_count} touching neighbor pairs")
    
    if max_distance_um > 0.0:
        print(f"Step 2: Finding additional neighbors within {max_distance_um} μm...")
        
        near_neighbor_pairs = find_near_neighbors_by_surface_dilation_3d(
            mask_3d, cell_ids, voxel_size_um, max_distance_um, cells_df,
            all_bboxes_with_halo, exclude_pairs=touching_pairs, n_jobs=n_jobs
        )
        
        neighbor_pairs = touching_neighbor_data + near_neighbor_pairs
        
        near_neighbor_count = len(near_neighbor_pairs)
        print(f"Found {near_neighbor_count} additional near-neighbor pairs")
        print(f"Total neighbor pairs: {touching_count} touching + {near_neighbor_count} near-neighbors = {len(neighbor_pairs)}")
    else:
        print("Returning only touching cells (max_distance_um = 0.0)")
        neighbor_pairs = touching_neighbor_data
    
    if neighbor_pairs:
        seen_pairs = set()
        deduped = []
        for n in neighbor_pairs:
            key = (int(n["cell_id_a"]), int(n["cell_id_b"]))
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            deduped.append(n)
        neighbor_pairs = deduped

        cursor = conn.cursor()
        neighbor_data = [
            (
                pair_id,
                n["cell_id_a"],
                n["cell_id_b"],
                n["cell_type_a"],
                n["cell_type_b"],
                n["neighbor_type"],
            )
            for pair_id, n in enumerate(neighbor_pairs, start=1)
        ]

        try:
            cursor.executemany(
                "INSERT INTO neighbors (pair_id, cell_id_a, cell_id_b, cell_type_a, cell_type_b, neighbor_type) VALUES (?, ?, ?, ?, ?, ?)",
                neighbor_data,
            )
            conn.commit()
            print(f"Successfully inserted {len(neighbor_pairs)} neighbor pairs into database")
        except sqlite3.IntegrityError as e:
            if "UNIQUE constraint failed" in str(e):
                print(
                    "Warning: UNIQUE constraint on insert; inserting sequentially and skipping duplicate edges"
                )
                next_id = 1
                inserted_count = 0
                for n in neighbor_pairs:
                    try:
                        cursor.execute(
                            "INSERT INTO neighbors (pair_id, cell_id_a, cell_id_b, cell_type_a, cell_type_b, neighbor_type) VALUES (?, ?, ?, ?, ?, ?)",
                            (
                                next_id,
                                n["cell_id_a"],
                                n["cell_id_b"],
                                n["cell_type_a"],
                                n["cell_type_b"],
                                n["neighbor_type"],
                            ),
                        )
                        next_id += 1
                        inserted_count += 1
                    except sqlite3.IntegrityError:
                        continue
                conn.commit()
                print(f"Successfully inserted {inserted_count} unique neighbor pairs into database")
            else:
                raise e
    else:
        print("No neighbor pairs found within maximum distance threshold")
    
    if save_surfaces_pickle:
        print(f"Saving global surface to: {save_surfaces_pickle}")
        surface_data = {
            'global_surface': global_surface,
            'metadata': {
                'shape': global_surface.shape,
                'total_surface_voxels': global_surface.sum(),
                'description': 'Global surface mask for all cells'
            }
        }
        save_surfaces_to_pickle(surface_data, save_surfaces_pickle)
        
        if 'surfaces' in save_surfaces_pickle:
            halo_bboxes_pickle = save_surfaces_pickle.replace('surfaces', 'halo_bboxes')
        elif save_surfaces_pickle.endswith('.pkl'):
            halo_bboxes_pickle = save_surfaces_pickle.replace('.pkl', '_halo_bboxes.pkl')
        else:
            halo_bboxes_pickle = save_surfaces_pickle + '_halo_bboxes.pkl'
        print(f"Saving halo bounding boxes to: {halo_bboxes_pickle}")
        halo_bboxes_data = {
            'all_bboxes_with_halo': all_bboxes_with_halo,
            'metadata': {
                'total_cells': len(all_bboxes_with_halo),
                'max_distance_um': max_distance_um,
                'voxel_size_um': voxel_size_um,
                'description': 'Halo-extended bounding boxes for all cells'
            }
        }
        save_surfaces_to_pickle(halo_bboxes_data, halo_bboxes_pickle)
    
    if save_graph_state_pickle:
        print(f"Saving complete graph state to: {save_graph_state_pickle}")
        df_neighbors = pd.read_sql_query("SELECT * FROM neighbors ORDER BY pair_id", conn)
        neighbor_pairs = df_neighbors.to_dict('records')
        
        parameters = {
            'max_distance_um': max_distance_um,
            'voxel_size_um': voxel_size_um,
            'cell_id_column': cell_id,
            'cell_type_column': cell_type,
            'n_jobs': n_jobs
        }
        
        save_graph_state_to_pickle(
            surfaces={'global_surface': global_surface},
            neighbor_pairs=neighbor_pairs,
            metadata_df=metadata_df,
            parameters=parameters,
            filepath=save_graph_state_pickle
        )
    
    return conn

def create_neighbor_edge_table_3d(
    ome_zarr_path: str,
    metadata_df: pd.DataFrame,
    max_distance_um: float = 0.5,
    voxel_size_um: tuple = (0.56, 0.28, 0.28),
    cell_id: str = 'CellID',
    cell_type: str = 'phenotype',
    output_csv: str = None,
    n_jobs: int = 1
) -> pd.DataFrame:
    import zarr
    
    print(f"Loading segmentation mask from: {ome_zarr_path}")
    
    try:
        zarr_group = zarr.open(ome_zarr_path, mode='r')
        if 'labels' in zarr_group:
            mask_3d = zarr_group['labels'][0, 0]  # Common ome-zarr structure
        elif '0' in zarr_group and '0' in zarr_group['0']:
            mask_3d = zarr_group['0']['0'][0, 0]  # Alternative structure
        else:
            mask_3d = None
            for key in zarr_group.keys():
                if hasattr(zarr_group[key], 'shape') and len(zarr_group[key].shape) >= 3:
                    # Load into memory and drop leading (t, c) axes so the mask is (z, y, x)
                    mask_3d = np.asarray(zarr_group[key][...])
                    while mask_3d.ndim > 3:
                        mask_3d = mask_3d[0]
                    break
            if mask_3d is None:
                raise ValueError("Could not find 3D segmentation mask in ome-zarr file")
    except Exception as e:
        raise ValueError(f"Error loading ome-zarr file: {e}")
    
    print(f"Mask shape: {mask_3d.shape}, dtype: {mask_3d.dtype}")
    
    if mask_3d.dtype.byteorder == '>': 
        print(f"Converting Big-endian data to native byte order for compatibility...")
        mask_3d = mask_3d.astype(mask_3d.dtype.newbyteorder('='))
        print(f"Converted to native byte order: {mask_3d.dtype}")
    
    neighbor_df = find_all_neighbors_by_surface_distance_3d(
        mask_3d=mask_3d,
        metadata_df=metadata_df,
        max_distance_um=max_distance_um,
        voxel_size_um=voxel_size_um,
        cell_id=cell_id,
        cell_type=cell_type,
        n_jobs=n_jobs
    )
    
    if output_csv:
        neighbor_df.to_csv(output_csv, index=False)
        print(f"Neighbor edge table saved to: {output_csv}")
    
    return neighbor_df

def create_neighbor_edge_table_database_3d(
    ome_zarr_path: str,
    metadata_df: pd.DataFrame,
    max_distance_um: float = 0.5,
    voxel_size_um: tuple = (0.56, 0.28, 0.28),
    db_path: str = 'cell_neighbor_pair_graph.db',
    cell_id: str = 'CellID',
    cell_type: str = 'phenotype',
    output_csv: str = None,
    output_anndata: str = None,
    n_jobs: int = 1,
    save_surfaces_pickle: str = None,
    load_surfaces_pickle: str = None,
    save_graph_state_pickle: str = None
) -> sqlite3.Connection:
    import zarr
    
    print(f"Loading segmentation mask from: {ome_zarr_path}")
    
    try:
        zarr_group = zarr.open(ome_zarr_path, mode='r')
        if 'labels' in zarr_group:
            mask_3d = zarr_group['labels'][0, 0]
        elif '0' in zarr_group and '0' in zarr_group['0']:
            mask_3d = zarr_group['0']['0'][0, 0]
        else:
            mask_3d = None
            for key in zarr_group.keys():
                if hasattr(zarr_group[key], 'shape') and len(zarr_group[key].shape) >= 3:
                    # Load into memory and drop leading (t, c) axes so the mask is (z, y, x)
                    mask_3d = np.asarray(zarr_group[key][...])
                    while mask_3d.ndim > 3:
                        mask_3d = mask_3d[0]
                    break
            if mask_3d is None:
                raise ValueError("Could not find 3D segmentation mask in ome-zarr file")
    except Exception as e:
        raise ValueError(f"Error loading ome-zarr file: {e}")
    
    print(f"Mask shape: {mask_3d.shape}, dtype: {mask_3d.dtype}")
    
    if mask_3d.dtype.byteorder == '>': 
        print(f"Converting Big-endian data to native byte order for compatibility...")
        mask_3d = mask_3d.astype(mask_3d.dtype.newbyteorder('='))
        print(f"Converted to native byte order: {mask_3d.dtype}")
    
    required_cols = [cell_id, cell_type]
    missing_cols = [col for col in required_cols if col not in metadata_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in metadata: {missing_cols}")
    
    conn = build_cell_graph_database_3d(
        mask_3d=mask_3d,
        metadata_df=metadata_df,
        max_distance_um=max_distance_um,
        voxel_size_um=voxel_size_um,
        db_path=db_path,
        cell_id=cell_id,
        cell_type=cell_type,
        n_jobs=n_jobs,
        save_surfaces_pickle=save_surfaces_pickle,
        load_surfaces_pickle=load_surfaces_pickle,
        save_graph_state_pickle=save_graph_state_pickle
    )
    
    # Export to CSV
    if output_csv:
        df_neighbors = pd.read_sql_query("SELECT * FROM neighbors ORDER BY pair_id", conn)
        df_neighbors.to_csv(output_csv, index=False)
        print(f"Neighbor edge table saved to: {output_csv}")
    
    # Optional AnnData / DuckDB (failures are non-fatal; SQLite + CSV + pickles already written)
    if output_anndata:
        export_to_anndata(conn, output_anndata)

    duckdb_output = db_path.replace('.db', '.duckdb')
    export_to_duckdb(conn, duckdb_output)

    return conn


def main(argv: Optional[List[str]] = None) -> None:
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description=(
            "Build the 3D cell neighbor graph from a cell segmentation. Touching neighbors "
            "are cells sharing a voxel face; near-neighbors are cells with any voxel inside "
            "the EDT dilation of a cell's surface by --max-distance-um. Writes "
            "<metadata>_neighbor_graph.db (+ .duckdb), <metadata>_neighbors_3d.csv, "
            "<metadata>_neighbors_3d.h5ad and the surfaces / graph-state pickles next to "
            "the metadata CSV unless paths are given."
        )
    )
    parser.add_argument("--segmentation-zarr", required=True,
                        help="Cell segmentation OME-Zarr (cell IDs as labels).")
    parser.add_argument("--metadata-csv", required=True,
                        help="Per-cell metadata CSV. Only the cell ID and cell type columns are used.")
    parser.add_argument("--max-distance-um", type=float, default=0.5,
                        help="Surface-to-surface threshold in um; 0 = touching only (default 0.5).")
    parser.add_argument("--voxel-size-um", type=float, nargs=3, default=[0.56, 0.28, 0.28],
                        metavar=("Z", "Y", "X"),
                        help="Voxel size in um, Z Y X order (default 0.56 0.28 0.28).")
    parser.add_argument("--cell-id", default="CellID",
                        help="Name of the metadata column holding the integer cell IDs that match "
                             "the segmentation mask labels (default CellID).")
    parser.add_argument("--cell-type", default="phenotype",
                        help="Name of the metadata column holding each cell's type/phenotype "
                             "(default phenotype).")
    parser.add_argument("--db-path", default=None, help="Output SQLite path (default: next to metadata).")
    parser.add_argument("--output-csv", default=None, help="Output edge CSV (default: next to metadata).")
    parser.add_argument("--output-anndata", default=None, help="Output .h5ad (default: next to metadata).")
    parser.add_argument("--load-surfaces-pickle", default=None,
                        help="Reuse a previously saved global-surface pickle.")
    parser.add_argument("--n-jobs", type=int, default=1,
                        help="Parallel workers for the per-cell EDT dilation (default 1).")
    args = parser.parse_args(argv)

    # Lazy import: the API wrapper imports this module.
    from ..api.wrapper_3d import find_cell_neighbors_3d

    try:
        find_cell_neighbors_3d(
            ome_zarr_path=args.segmentation_zarr,
            metadata_csv_path=args.metadata_csv,
            max_distance_um=args.max_distance_um,
            voxel_size_um=tuple(args.voxel_size_um),
            cell_id=args.cell_id,
            cell_type=args.cell_type,
            db_path=args.db_path,
            output_csv=args.output_csv,
            output_anndata=args.output_anndata,
            n_jobs=args.n_jobs,
            load_surfaces_pickle=args.load_surfaces_pickle,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
