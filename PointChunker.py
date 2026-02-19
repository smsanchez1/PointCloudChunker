import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple, Optional
import json


@dataclass
class BoundingBox:
    min_x: float
    min_y: float
    min_z: float
    max_x: float
    max_y: float
    max_z: float

    def expand(self, margin):
        return BoundingBox(
            self.min_x - margin, self.min_y - margin, self.min_z - margin,
            self.max_x + margin, self.max_y + margin, self.max_z + margin
        )


class E57Reader:

    def __init__(self, filepath: str):
        try:
            import pye57
            self.pye57 = pye57
            self.e57 = pye57.E57(filepath)
            self.filepath = filepath
            print(f"E57 file opened: {self.e57.scan_count} scan(s) found")
        except ImportError:
            raise ImportError(
                "pye57 library not installed. Install with: pip install pye57"
            )

    def get_bounds(self) -> BoundingBox:
        min_x = min_y = min_z = float('inf')
        max_x = max_y = max_z = float('-inf')

        for scan_index in range(self.e57.scan_count):
            try:
                header = self.e57.get_header(scan_index)

                if 'cartesianBounds' in header:
                    bounds = header['cartesianBounds']
                    min_x = min(min_x, bounds['xMinimum'])
                    max_x = max(max_x, bounds['xMaximum'])
                    min_y = min(min_y, bounds['yMinimum'])
                    max_y = max(max_y, bounds['yMaximum'])
                    min_z = min(min_z, bounds['zMinimum'])
                    max_z = max(max_z, bounds['zMaximum'])
                else:
                    print(f"  Scan {scan_index}: No bounds in header, scanning data...")
                    data = self.e57.read_scan(
                        scan_index,
                        colors=False,
                        ignore_missing_fields=True
                    )
                    if 'cartesianX' in data:
                        min_x = min(min_x, data['cartesianX'].min())
                        max_x = max(max_x, data['cartesianX'].max())
                        min_y = min(min_y, data['cartesianY'].min())
                        max_y = max(max_y, data['cartesianY'].max())
                        min_z = min(min_z, data['cartesianZ'].min())
                        max_z = max(max_z, data['cartesianZ'].max())
            except Exception as e:
                print(f"  Warning: Error reading scan {scan_index}: {e}")
                continue

        if min_x == float('inf'):
            raise ValueError("Could not determine bounds from E57 file")

        return BoundingBox(min_x, min_y, min_z, max_x, max_y, max_z)

    def _normalize_colors(self, red: np.ndarray, green: np.ndarray, blue: np.ndarray) -> np.ndarray:
        r = red.astype(np.float64)
        g = green.astype(np.float64)
        b = blue.astype(np.float64)

        max_val = max(r.max(), g.max(), b.max()) if len(r) > 0 else 0.0

        if max_val <= 1.0:
            r, g, b = r * 255.0, g * 255.0, b * 255.0
        elif max_val <= 255.0:
            pass
        else:
            r = r / 65535.0 * 255.0
            g = g / 65535.0 * 255.0
            b = b / 65535.0 * 255.0

        return np.column_stack([
            np.clip(r, 0, 255).astype(np.uint8),
            np.clip(g, 0, 255).astype(np.uint8),
            np.clip(b, 0, 255).astype(np.uint8),
        ])

    def read_chunk(self, chunk_bbox: BoundingBox) -> Tuple[np.ndarray, np.ndarray]:
        points_list = []
        colors_list = []

        for scan_index in range(self.e57.scan_count):
            try:
                data = self.e57.read_scan(
                    scan_index,
                    colors=True,
                    ignore_missing_fields=True
                )

                x = data['cartesianX']
                y = data['cartesianY']
                z = data['cartesianZ']

                mask = (
                    (x >= chunk_bbox.min_x) & (x <= chunk_bbox.max_x) &
                    (y >= chunk_bbox.min_y) & (y <= chunk_bbox.max_y) &
                    (z >= chunk_bbox.min_z) & (z <= chunk_bbox.max_z)
                )

                if np.any(mask):
                    xyz = np.column_stack([x[mask], y[mask], z[mask]])
                    points_list.append(xyz)

                    if 'colorRed' in data:
                        rgb = self._normalize_colors(
                            data['colorRed'][mask],
                            data['colorGreen'][mask],
                            data['colorBlue'][mask],
                        )
                        colors_list.append(rgb)
                    else:
                        colors_list.append(np.zeros((xyz.shape[0], 3), dtype=np.uint8))

            except Exception as e:
                print(f"  Warning: Error reading scan {scan_index}: {e}")
                continue

        if points_list:
            return np.vstack(points_list), np.vstack(colors_list)
        else:
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.uint8)


class LASReader:

    def __init__(self, filepath: str):
        try:
            import laspy
            self.laspy = laspy
            self.filepath = filepath
            print(f"LAS/LAZ file opened")
        except ImportError:
            raise ImportError(
                "laspy library not installed. Install with: pip install laspy"
            )

    def get_bounds(self) -> BoundingBox:
        with self.laspy.open(self.filepath) as las:
            header = las.header
            return BoundingBox(
                header.x_min, header.y_min, header.z_min,
                header.x_max, header.y_max, header.z_max
            )

    def read_chunk(self, chunk_bbox: BoundingBox) -> Tuple[np.ndarray, np.ndarray]:
        with self.laspy.open(self.filepath) as las:
            points_list = []
            colors_list = []

            for points in las.chunk_iterator(1_000_000):
                mask = (
                    (points.x >= chunk_bbox.min_x) & (points.x <= chunk_bbox.max_x) &
                    (points.y >= chunk_bbox.min_y) & (points.y <= chunk_bbox.max_y) &
                    (points.z >= chunk_bbox.min_z) & (points.z <= chunk_bbox.max_z)
                )

                if np.any(mask):
                    xyz = np.vstack([points.x[mask], points.y[mask], points.z[mask]]).T
                    points_list.append(xyz)

                    try:
                        rgb = np.vstack([
                            points.red[mask],
                            points.green[mask],
                            points.blue[mask]
                        ]).T
                        colors_list.append(rgb)
                    except:
                        colors_list.append(np.zeros((xyz.shape[0], 3), dtype=np.uint8))

            if points_list:
                return np.vstack(points_list), np.vstack(colors_list)
            else:
                return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.uint8)


class PointCloudChunker:

    def __init__(self, chunk_size: float = 50.0, overlap: float = 5.0):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.reader = None

    def open_file(self, filepath: str):
        ext = Path(filepath).suffix.lower()

        if ext == '.e57':
            self.reader = E57Reader(filepath)
        elif ext in ['.las', '.laz']:
            self.reader = LASReader(filepath)
        else:
            raise ValueError(f"Unsupported file format: {ext}. Supported: .e57, .las, .laz")

        return self.reader

    def get_point_cloud_bounds(self) -> BoundingBox:
        if self.reader is None:
            raise RuntimeError("No file opened. Call open_file() first.")
        return self.reader.get_bounds()

    def generate_chunks(self, bounds: BoundingBox) -> List[BoundingBox]:
        chunks = []

        x = bounds.min_x
        while x < bounds.max_x:
            y = bounds.min_y
            while y < bounds.max_y:
                chunk_bbox = BoundingBox(
                    min_x=x,
                    min_y=y,
                    min_z=bounds.min_z,
                    max_x=min(x + self.chunk_size, bounds.max_x),
                    max_y=min(y + self.chunk_size, bounds.max_y),
                    max_z=bounds.max_z
                )
                chunks.append(chunk_bbox)
                y += (self.chunk_size - self.overlap)
            x += (self.chunk_size - self.overlap)

        return chunks

    def extract_chunk(self, chunk_bbox: BoundingBox) -> Tuple[np.ndarray, np.ndarray]:
        if self.reader is None:
            raise RuntimeError("No file opened. Call open_file() first.")
        return self.reader.read_chunk(chunk_bbox)


class ChunkSaver:

    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir) / "chunks"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save_chunk(self, points: np.ndarray, colors: np.ndarray,
                   chunk_id: int, chunk_bbox: BoundingBox) -> Optional[Path]:
        if len(points) == 0:
            return None

        filename = f"chunk_{chunk_id:06d}.ply"
        filepath = self.output_dir / filename

        self._save_as_ply(points, colors, filepath)

        metadata = {
            'chunk_id': chunk_id,
            'num_points': len(points),
            'bbox_min': [float(chunk_bbox.min_x), float(chunk_bbox.min_y), float(chunk_bbox.min_z)],
            'bbox_max': [float(chunk_bbox.max_x), float(chunk_bbox.max_y), float(chunk_bbox.max_z)]
        }
        meta_filepath = self.output_dir / f"chunk_{chunk_id:06d}_meta.json"
        with open(meta_filepath, 'w') as f:
            json.dump(metadata, f, indent=2)

        print(f"  Saved: {filepath.name}  ({len(points):,} points, "
              f"{filepath.stat().st_size / 1024 / 1024:.2f} MB)")

        return filepath

    def _save_as_ply(self, points: np.ndarray, colors: np.ndarray, filepath: Path):
        has_colors = colors.shape[0] == points.shape[0] and colors.shape[1] == 3

        with open(filepath, 'w') as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(points)}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")

            if has_colors:
                f.write("property uchar red\n")
                f.write("property uchar green\n")
                f.write("property uchar blue\n")

            f.write("end_header\n")

            if has_colors:
                if colors.dtype != np.uint8:
                    if colors.max() > 255:
                        colors_uint8 = (colors / 65535.0 * 255).astype(np.uint8)
                    else:
                        colors_uint8 = colors.astype(np.uint8)
                else:
                    colors_uint8 = colors

                for i in range(len(points)):
                    f.write(f"{points[i, 0]:.6f} {points[i, 1]:.6f} {points[i, 2]:.6f} "
                            f"{colors_uint8[i, 0]} {colors_uint8[i, 1]} {colors_uint8[i, 2]}\n")
            else:
                for i in range(len(points)):
                    f.write(f"{points[i, 0]:.6f} {points[i, 1]:.6f} {points[i, 2]:.6f}\n")


def process_point_cloud(input_file: str, output_dir: str,
                        chunk_size: float = 50.0, overlap: float = 5.0):

    print(f"Processing point cloud: {input_file}")
    print(f"Chunk size: {chunk_size}m, Overlap: {overlap}m")

    chunker = PointCloudChunker(chunk_size=chunk_size, overlap=overlap)
    saver = ChunkSaver(output_dir)

    print("\n1. Opening point cloud file...")
    chunker.open_file(input_file)

    print("\n2. Analyzing point cloud bounds...")
    bounds = chunker.get_point_cloud_bounds()
    print(f"   Bounds: X[{bounds.min_x:.2f}, {bounds.max_x:.2f}], "
          f"Y[{bounds.min_y:.2f}, {bounds.max_y:.2f}], "
          f"Z[{bounds.min_z:.2f}, {bounds.max_z:.2f}]")
    print(f"   Extent: {bounds.max_x - bounds.min_x:.2f}m × "
          f"{bounds.max_y - bounds.min_y:.2f}m")

    print("\n3. Generating spatial chunks...")
    chunks = chunker.generate_chunks(bounds)
    print(f"   Created {len(chunks)} chunks")

    print("\n4. Extracting and saving chunks...")
    saved = 0
    skipped = 0

    for i, chunk_bbox in enumerate(chunks):
        print(f"\n   Chunk {i + 1}/{len(chunks)}  "
              f"X[{chunk_bbox.min_x:.2f}, {chunk_bbox.max_x:.2f}]  "
              f"Y[{chunk_bbox.min_y:.2f}, {chunk_bbox.max_y:.2f}]")

        points, colors = chunker.extract_chunk(chunk_bbox)
        print(f"   Loaded {len(points):,} points")

        if len(points) == 0:
            print("   Skipping empty chunk")
            skipped += 1
            continue

        saver.save_chunk(points, colors, i, chunk_bbox)
        saved += 1

    print(f"\n✓ Done!")
    print(f"  Chunks saved:   {saved}")
    print(f"  Chunks skipped: {skipped} (empty)")
    print(f"  Output folder:  {saver.output_dir}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python point_cloud_chunker.py <input_file> [output_dir] [chunk_size] [overlap]")
        print("\nSupported formats: .e57, .las, .laz")
        print("\nExamples:")
        print("  python point_cloud_chunker.py city_scan.e57 ./output 50 5")
        print("  python point_cloud_chunker.py scan.laz ./output 30 3")
        sys.exit(1)

    input_file  = sys.argv[1]
    output_dir  = sys.argv[2] if len(sys.argv) > 2 else "./output"
    chunk_size  = float(sys.argv[3]) if len(sys.argv) > 3 else 50.0
    overlap     = float(sys.argv[4]) if len(sys.argv) > 4 else 5.0

    process_point_cloud(input_file, output_dir, chunk_size, overlap)
