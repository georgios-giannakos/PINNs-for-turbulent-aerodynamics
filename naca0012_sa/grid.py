"""Read the TMR Numerical Analysis Family II files without modifying coordinates."""

import argparse
import gzip
import hashlib
import shutil
import urllib.request
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import shapely

URL = "https://www.nasa.gov/wp-content/uploads/2026/02/naca0012numerics-grids.zip"
LEVELS = {l: (1 + 112 * 2 ** (7 - l), 1 + 32 * 2 ** (7 - l)) for l in range(1, 8)}


def filename(level):
    return f"n0012familyII.{level}.p2dfmt.gz"


def fetch(target):
    partial = target.with_suffix(".part")
    if target.exists():
        raise FileExistsError(target)
    with urllib.request.urlopen(URL) as source, partial.open("wb") as out:
        shutil.copyfileobj(source, out, length=2**20)
    with ZipFile(partial) as archive:
        for level in LEVELS:
            member(archive, level)
    partial.rename(target)


def member(archive, level):
    found = [p for p in archive.namelist() if Path(p).name == filename(level)]
    if len(found) != 1:
        raise ValueError(
            f"Expected one {filename(level)} in NASA Numerical Analysis ZIP. "
            "The original validation ZIP is a different grid."
        )
    return found[0]


def load(path, level):
    path = Path(path)
    if path.suffix == ".zip":
        with ZipFile(path) as archive:
            packed = archive.read(member(archive, level))
    elif path.name == filename(level):
        packed = path.read_bytes()
    else:
        raise ValueError(f"Supply the official ZIP or {filename(level)}")
    raw = gzip.decompress(packed)
    digest = hashlib.sha256(raw).hexdigest()
    manifest = Path(__file__).with_name("familyII.sha256").read_text().splitlines()
    expected = {name: sha for sha, name in (line.split() for line in manifest)}
    if digest != expected[filename(level)]:
        raise ValueError("PLOT3D bytes differ from NASA Numerical Analysis Family II")
    ni, nj = LEVELS[level]
    data = np.fromstring(raw, dtype=np.float64, sep=" ")
    if data.shape != (3 + 2 * ni * nj,) or tuple(data[:3]) != (1, ni, nj):
        raise ValueError("Invalid single-block formatted PLOT3D header or length")
    xy = data[3:].reshape(2, nj, ni).transpose(1, 2, 0).copy()
    check(xy)
    return xy, digest


def check(xy):
    nj, ni, _ = xy.shape
    k = 3 * (ni - 1) // 14  # 24 wake intervals at L7, doubled per refinement
    if not np.isfinite(xy).all() or (ni, nj) not in LEVELS.values():
        raise ValueError("Invalid coordinates or dimensions")
    if not np.allclose(xy[0, : k + 1], xy[0, : -k - 2 : -1], atol=1e-12, rtol=0):
        raise ValueError("Broken one-to-one wake or open trailing edge")
    if not np.allclose(xy[0, [k, ni // 2]], [[1, 0], [0, 0]], atol=1e-6, rtol=0):
        raise ValueError("Unexpected LE/TE coordinates")
    if not (xy[0, k + 1, 1] < 0 < xy[0, -k - 2, 1] and xy[-1, ni // 2, 0] < -400):
        raise ValueError("Unexpected C-grid orientation or extent")


def distances(xy):
    """Minimum over all wall segments, including their endpoints, in chord units."""
    k = 3 * (xy.shape[1] - 1) // 14
    w = xy[0, k:-k]
    tree = shapely.STRtree(shapely.linestrings(np.stack((w[:-1], w[1:]), axis=1)))
    flat = xy.reshape(-1, 2)
    d = np.empty(len(flat))
    for start in range(0, len(flat), 65536):
        pts = shapely.points(flat[start : start + 65536])
        ids, vals = tree.query_nearest(pts, return_distance=True, all_matches=False)
        d[start + ids[0]] = vals
    d = d.reshape(xy.shape[:2])
    if np.any(d[1:] <= 0) or np.any(d[0, :k] <= 0) or np.any(d[0, k:-k] != 0):
        raise ValueError("Invalid wall distances")
    return d


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path)
    parser.add_argument("--download", action="store_true", help="Download NASA ZIP first")
    parser.add_argument("--level", type=int, choices=LEVELS, default=3)
    args = parser.parse_args()
    if args.download:
        fetch(args.grid)
    xy, sha = load(args.grid, args.level)
    print("Family II", args.level, xy.shape, sha)
