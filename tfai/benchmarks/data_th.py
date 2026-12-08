"""Read Data_TH CGNS fluid-node data and prepare an immutable training cache."""
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import h5py
import numpy as np

FIELDS = ("VelocityX", "VelocityY", "VelocityZ", "Pressure", "Temperature")
UNITS = ("m/s", "m/s", "m/s", "Pa", "K")
SCHEMES = ("ORI", "TLW", "GE_E3")
SPLITS = dict(train=(1, 2, 3, 4, 5), validation=(6,), test=(7,))
ROLE_NAMES = ("interior", "wall_fsi", "opening", "periodic", "intersection_or_unknown")
BLOCK = 262144
SCHEMA = "data-th-fluid-vertex-v1"
COLUMNS = ("inlet_total_pressure", "inlet_total_temperature", "outlet_backpressure",
           "cooling_temperature", "cooling_leading_edge", "cooling_pressure_side",
           "cooling_trailing_edge", "cooling_shroud", "cooling_hub")


def conditions(path):
    namespace = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with ZipFile(path) as archive:
        rows = ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml"))
        strings = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
    shared = ["".join(item.itertext()) for item in strings]
    table = []
    for row in rows.findall("x:sheetData/x:row", namespace):
        values = {}
        for cell in row:
            value = cell.findtext("x:v", namespaces=namespace)
            if value is not None:
                value = shared[int(value)] if cell.get("t") == "s" else float(value)
                values[re.sub(r"\d+", "", cell.attrib["r"])] = value
        table.append(values)
    if [table[0].get(c) for c in "BCDE"] != ["进口总压，Pa", "进口总温，K", "出口背压，Pa", "冷气温度，K"]:
        raise ValueError("Unexpected Data_TH workbook columns")
    result = {}
    for row in table[2:]:
        case = int(re.fullmatch(r"工况(\d+)", row["A"]).group(1))
        if case in result:
            raise ValueError(f"Duplicate operating condition {case}")
        values = [row[c] for c in "BCDEFGHIJ"]
        if not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError(f"Invalid operating conditions in row {case}")
        result[case] = dict(zip(COLUMNS, values))
    if set(result) != {case for split in SPLITS.values() for case in split}:
        raise ValueError("The operating-condition workbook must cover case001–007")
    return result


def dataset_hash(dataset):
    digest = hashlib.sha256()
    digest.update(str((dataset.dtype.str, dataset.shape)).encode())
    step = max(1, BLOCK // max(1, int(np.prod(dataset.shape[1:]))))
    for start in range(0, len(dataset), step):
        digest.update(np.ascontiguousarray(dataset[start:start + step]).tobytes())
    return digest.hexdigest()


def grid_signature(zone):
    arrays = {f"GridCoordinates/Coordinate{axis}/ data": zone[f"GridCoordinates/Coordinate{axis}/ data"]
              for axis in "XYZ"}
    for name, element in zone.items():
        if element.attrs.get("label") == b"Elements_t":
            for key in ("", "ElementRange/", "ElementStartOffset/", "ElementConnectivity/"):
                if key + " data" in element:
                    path = f"{name}/{key} data"
                    arrays[path] = zone[path]
    return {name: dataset_hash(value) for name, value in sorted(arrays.items())}


def face_vertices(section, nodes):
    kind = int(section[" data"][0])
    conn = section["ElementConnectivity/ data"][:]
    start, end = section["ElementRange/ data"][:]
    count = int(end - start + 1)
    widths = {5: 3, 7: 4}
    if kind in widths:
        if len(conn) != count * widths[kind]:
            raise ValueError(f"Inconsistent face connectivity: {section.name}")
    elif kind == 20:
        offsets = section["ElementStartOffset/ data"][:]
        if len(offsets) != count + 1 or offsets[0] != 0 or offsets[-1] != len(conn):
            raise ValueError(f"Inconsistent face offsets: {section.name}")
        widths_seen = np.diff(offsets)
        if not np.isin(widths_seen, (4, 5)).all() or not np.array_equal(conn[offsets[:-1]], np.where(widths_seen == 4, 5, 7)):
            raise ValueError(f"Unsupported mixed face type: {section.name}")
        keep = np.ones(len(conn), dtype=bool)
        keep[offsets[:-1]] = False
        conn = conn[keep]
    else:
        raise ValueError(f"Unsupported boundary element section: {section.name} ({kind})")
    if conn.min() < 1 or conn.max() > nodes:
        raise ValueError(f"Boundary connectivity references invalid nodes: {section.name}")
    return np.unique(conn) - 1


def boundary_role(zone, nodes):
    masks = np.zeros(nodes, dtype=np.uint8)
    audits = {}
    for name, bc in zone["ZoneBC"].items():
        if not isinstance(bc, h5py.Group):
            continue
        role = 4
        lowered = name.lower()
        if "wall" in lowered or "fsi interface" in lowered:
            role = 1
        elif "inlet" in lowered or "outlet" in lowered:
            role = 2
        elif "per side" in lowered or "periodic" in lowered:
            role = 3
        if name not in zone:
            raise ValueError(f"No named face section for {name}")
        ids = face_vertices(zone[name], nodes)
        masks[ids] |= 1 << role
        points = bc["PointList/ data"][:]
        audits[name] = dict(role=ROLE_NAMES[role], face_nodes=len(ids),
                            point_list_outside_node_range=int(np.count_nonzero((points < 1) | (points > nodes))))
    roles = np.full(nodes, 4, dtype=np.uint8)
    roles[masks == 0] = 0
    for role in (1, 2, 3):
        roles[masks == (1 << role)] = role
    return roles, audits


def copy_solution(folder, zone, case, n):
    solution = zone["FlowSolution"]
    if "GridLocation" in solution and solution["GridLocation/ data"][()].tobytes() != b"Vertex":
        raise ValueError(f"Expected Vertex solution at {solution.name}")
    fields = [solution[f"{key}/ data"] for key in FIELDS]
    if any(field.shape != (n,) for field in fields):
        raise ValueError(f"FlowSolution fields do not match {n} vertices")
    output = np.lib.format.open_memmap(folder / f"case{case:03}.npy", mode="w+", dtype=np.float32, shape=(n, len(FIELDS)))
    total = np.zeros(len(FIELDS))
    square = np.zeros(len(FIELDS))
    for start in range(0, n, BLOCK):
        block = slice(start, start + BLOCK)
        data = np.column_stack([field[block] for field in fields]).astype(np.float32, copy=False)
        if not np.isfinite(data).all() or (data[:, -1] <= 0).any():
            raise ValueError(f"Invalid flow values in case {case}")
        output[block] = data
        if case in SPLITS["train"]:
            work = data.astype(np.float64)
            total += work.sum(0)
            square += np.square(work).sum(0)
    output.flush()
    return total, square


def checked_sources(root, schemes, operating):
    """Open all requested CGNS headers before doing the expensive conversion."""
    sources = {}
    for scheme in schemes:
        for case, bc in operating.items():
            matches = sorted((root / scheme).glob(f"case{case:03}_*/*_FSI.cgns"))
            if len(matches) != 1:
                raise ValueError(f"Expected one CGNS for {scheme}/case{case:03} under {root}, found {len(matches)}")
            source = matches[0]
            if not source.parent.name.endswith(f"_{int(bc['outlet_backpressure'] / 1000)}kpa"):
                raise ValueError(f"Wrong pressure label in directory: {source}")
            try:
                with h5py.File(source, "r"):
                    pass
            except OSError as error:
                message = f"Cannot open CGNS {source} ({source.stat().st_size} bytes): {error}"
                if "truncated file" in str(error):
                    message += ". Recopy the complete CGNS from the source before retrying."
                raise OSError(message) from error
            sources[scheme, case] = source
    return sources


def prepare(root, output, schemes):
    operating = conditions(root / "工况参数.xlsx")
    sources = checked_sources(root, schemes, operating)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    staged = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    metadata = {}
    try:
        for scheme in schemes:
            folder = staged / scheme
            folder.mkdir()
            meshes, cases, stats = {}, {}, {}
            sums = np.zeros(len(FIELDS))
            squares = np.zeros(len(FIELDS))
            for case, bc in operating.items():
                source = sources[scheme, case]
                with h5py.File(source, "r") as handle:
                    base, = [group for group in handle.values() if isinstance(group, h5py.Group) and "HPT_S1" in group]
                    zone = base["HPT_S1"]
                    n = int(zone[" data"][0].item())
                    mesh = grid_signature(zone)
                    if not meshes:
                        meshes = mesh
                        xyz = np.column_stack([zone[f"GridCoordinates/Coordinate{axis}/ data"][:] for axis in "XYZ"])
                        if xyz.shape != (n, 3) or not np.isfinite(xyz).all():
                            raise ValueError(f"Invalid coordinates in {source}")
                        np.save(folder / "xyz.npy", xyz.astype(np.float32))
                        np.save(folder / "original_node_ids.npy", np.arange(1, n + 1, dtype=np.int32))
                        roles, _ = boundary_role(zone, n)
                        np.save(folder / "roles.npy", roles)
                        stats = dict(nodes=n, bounds=[xyz.min(0).tolist(), xyz.max(0).tolist()],
                                     role_counts=np.bincount(roles, minlength=5).tolist())
                    elif mesh != meshes:
                        raise ValueError(f"CFX grid differs within {scheme}: {source}")
                    _, audit = boundary_role(zone, n)
                    total, square = copy_solution(folder, zone, case, n)
                    sums += total
                    squares += square
                    cases[str(case)] = dict(source=str(source.relative_to(root)), conditions=bc, boundaries=audit)
                    print(f"{scheme} case{case:03}: {n:,} fluid vertices", flush=True)
            count = stats["nodes"] * len(SPLITS["train"])
            mean = sums / count
            std = np.sqrt(np.maximum(0, squares / count - mean**2))
            metadata[scheme] = dict(**stats, grid_sha256=meshes, cases=cases,
                                    statistics=dict(source_split="train", count=count, mean=mean.tolist(), std=std.tolist()))
        manifest = dict(schema=SCHEMA, fields=FIELDS, units=UNITS, splits=SPLITS, roles=ROLE_NAMES, schemes=metadata,
                        coordinate_unit="m", reference_status="native CFX frame; solver/export conventions require confirmation",
                        topology="verified via raw CGNS hashes; retain the source CGNS for connectivity")
        (staged / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        staged.rename(output)
    finally:
        shutil.rmtree(staged, ignore_errors=True)


def sample_ids(xyz, roles, count, seed=42):
    """Fixed spatial and boundary-stratified representative set, in CGNS node order."""
    if count == 0 or count >= len(xyz):
        return np.arange(len(xyz))
    if count < 1:
        raise ValueError("Sample count cannot be negative")
    rng = np.random.default_rng(seed)
    lower, upper = xyz.min(0), xyz.max(0)
    bins = ((xyz - lower) / np.maximum(upper - lower, 1e-10) * 12).astype(np.int32).clip(0, 11)
    group = ((bins[:, 0] * 12 + bins[:, 1]) * 12 + bins[:, 2]) * 5 + roles
    rng_order = rng.permutation(len(xyz))
    permutation = np.argsort(group[rng_order], kind="stable")
    ordered = rng_order[permutation]
    ordered_groups = group[ordered]
    first = np.r_[True, ordered_groups[1:] != ordered_groups[:-1]]
    position = np.arange(len(xyz))
    rounds = position - np.maximum.accumulate(np.where(first, position, 0))
    # Allocate an initial draw to each occupied stratum, then approximately
    # preserve its population share as the sample grows.
    stratum_size = np.bincount(group)[ordered_groups]
    priority = rounds / stratum_size
    selection = np.lexsort((rng.random(len(xyz)), priority))[:count]
    return np.sort(ordered[selection])
