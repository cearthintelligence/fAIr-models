"""Synthetic, georeferenced chip fixture for adapter tests (not release sample)."""

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import transform_geom


def create_toy_data(root):
    root = Path(root)
    folder = root / "chips"
    folder.mkdir(parents=True, exist_ok=True)
    features = []
    z = 19
    world = 20037508.342789244
    size = 2 * world / 2**z
    for x in [100000, 100004]:
        y = 100000
        left = -world + x * size
        r = left + size
        t = world - y * size
        b = t - size
        rgb = np.zeros((3, 256, 256), np.uint8)
        rgb[:, :, :128] = [30, 90, 150][0]
        rgb[1, :, :128] = 90
        rgb[2, :, :128] = 150
        rgb[:, :, 128:] = 160
        path = folder / f"OAM-{x}-{y}-{z}.tif"
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=256,
            height=256,
            count=3,
            dtype="uint8",
            crs="EPSG:3857",
            transform=from_bounds(left, b, r, t, 256, 256),
        ) as f:
            f.write(rgb)
        for k, (a, c) in enumerate([(left, (left + r) / 2), ((left + r) / 2, r)]):
            polygon = {
                "type": "Polygon",
                "coordinates": [[(a, b), (c, b), (c, t), (a, t), (a, b)]],
            }
            features.append(
                {
                    "type": "Feature",
                    "geometry": transform_geom("EPSG:3857", "EPSG:4326", polygon),
                    "properties": {
                        "label": 1 - k,
                        "class": "water" if k == 0 else "non-water",
                    },
                }
            )
    labels = root / "labels.geojson"
    labels.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    return {"image": str(folder)}, str(labels)


@pytest.fixture(scope="session")
def generate_toy_dataset(tmp_path_factory):
    return create_toy_data(tmp_path_factory.mktemp("floodlens"))
