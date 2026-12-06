import dask
import dask.array as da
import dask.dataframe as dd
import mahotas.features
import numpy as np
import pandas as pd
import skimage.exposure
import skimage.measure
import skimage.util

HARALICK_FEATURES = [
    "AngularSecondMoment",
    "Contrast",
    "Correlation",
    "Variance",
    "InverseDifferenceMoment",
    "SumAverage",
    "SumVariance",
    "SumEntropy",
    "Entropy",
    "DifferenceVariance",
    "DifferenceEntropy",
    "InfoMeas1",
    "InfoMeas2",
]
N_DIRECTIONS = 4

def _column_names(levels: int, distance: int) -> list[str]:
    return [
        f"Texture_{feature}_{distance:d}_{direction:02d}_{levels:d}"
        for direction in range(N_DIRECTIONS)
        for feature in HARALICK_FEATURES
    ]

def _mean_column_names(levels: int, distance: int) -> list[str]:
    return [f"Texture_{feature}_{distance:d}_{levels:d}" for feature in HARALICK_FEATURES]

def _direction_mean(raw: pd.DataFrame, levels: int, distance: int) -> pd.DataFrame:
    values = raw.to_numpy().reshape(len(raw), N_DIRECTIONS, len(HARALICK_FEATURES))
    return pd.DataFrame(values.mean(axis=1), columns=_mean_column_names(levels, distance), index=raw.index)

def _mean_range_column_names(levels: int, distance: int) -> list[str]:
    return [
        f"Texture_{feature}_{stat}_{distance:d}_{levels:d}"
        for stat in ("Mean", "Range")
        for feature in HARALICK_FEATURES
    ]

def _direction_mean_range(raw: pd.DataFrame, levels: int, distance: int) -> pd.DataFrame:
    values = raw.to_numpy().reshape(len(raw), N_DIRECTIONS, len(HARALICK_FEATURES))
    stats = np.concatenate([values.mean(axis=1), np.ptp(values, axis=1)], axis=1)
    return pd.DataFrame(stats, columns=_mean_range_column_names(levels, distance), index=raw.index)

DIRECTION_GROUPS = {
    "HorizontalVertical": [0, 2],
    "Diagonal": [1, 3],
}

def _mean_grouped_column_names(levels: int, distance: int) -> list[str]:
    return [
        f"Texture_{feature}_{group}_{distance:d}_{levels:d}"
        for group in DIRECTION_GROUPS
        for feature in HARALICK_FEATURES
    ]

def _direction_mean_grouped(raw: pd.DataFrame, levels: int, distance: int) -> pd.DataFrame:
    values = raw.to_numpy().reshape(len(raw), N_DIRECTIONS, len(HARALICK_FEATURES))
    stats = np.concatenate([values[:, idx, :].mean(axis=1) for idx in DIRECTION_GROUPS.values()], axis=1)
    return pd.DataFrame(stats, columns=_mean_grouped_column_names(levels, distance), index=raw.index)

def _mean_range_grouped_column_names(levels: int, distance: int) -> list[str]:
    return [
        f"Texture_{feature}_{group}_{stat}_{distance:d}_{levels:d}"
        for group in DIRECTION_GROUPS
        for stat in ("Mean", "Range")
        for feature in HARALICK_FEATURES
    ]

def _direction_mean_range_grouped(raw: pd.DataFrame, levels: int, distance: int) -> pd.DataFrame:
    values = raw.to_numpy().reshape(len(raw), N_DIRECTIONS, len(HARALICK_FEATURES))
    stats = []
    for idx in DIRECTION_GROUPS.values():
        group_values = values[:, idx, :]
        stats += [group_values.mean(axis=1), np.ptp(group_values, axis=1)]
    return pd.DataFrame(np.concatenate(stats, axis=1), columns=_mean_range_grouped_column_names(levels, distance), index=raw.index)

def _haralick_cellprofiler(pixel_data: np.ndarray, levels: int, distance: int) -> pd.DataFrame:
    labels = (pixel_data != 0).astype(np.int32)

    pixel_data = skimage.util.img_as_ubyte(pixel_data)
    if levels != 256:
        pixel_data = skimage.exposure.rescale_intensity(
            pixel_data, in_range=(0, 255), out_range=(0, levels - 1)
        ).astype(np.uint8)

    features = np.full((N_DIRECTIONS, len(HARALICK_FEATURES)), np.nan)
    for prop in skimage.measure.regionprops(labels, pixel_data):
        try:
            features[:, :] = mahotas.features.haralick(prop["image_intensity"], distance=distance, ignore_zeros=True)
        except ValueError:
            pass

    features[~np.isfinite(features)] = 0
    return pd.DataFrame([features.ravel()], columns=_column_names(levels, distance))

def measure_texture(image: da.Array, levels: int, distance: int) -> dict:
    meta = pd.DataFrame({name: pd.Series(dtype=np.float64) for name in _column_names(levels, distance)})
    result = dask.delayed(_haralick_cellprofiler)(image, levels, distance)
    raw = dd.from_delayed([result], meta=meta)
    mean_meta = pd.DataFrame({name: pd.Series(dtype=np.float64) for name in _mean_column_names(levels, distance)})
    mean = raw.map_partitions(_direction_mean, levels, distance, meta=mean_meta)
    mean_range_meta = pd.DataFrame({name: pd.Series(dtype=np.float64) for name in _mean_range_column_names(levels, distance)})
    mean_range = raw.map_partitions(_direction_mean_range, levels, distance, meta=mean_range_meta)
    mean_grouped_meta = pd.DataFrame({name: pd.Series(dtype=np.float64) for name in _mean_grouped_column_names(levels, distance)})
    mean_grouped = raw.map_partitions(_direction_mean_grouped, levels, distance, meta=mean_grouped_meta)
    mean_range_grouped_meta = pd.DataFrame({name: pd.Series(dtype=np.float64) for name in _mean_range_grouped_column_names(levels, distance)})
    mean_range_grouped = raw.map_partitions(_direction_mean_range_grouped, levels, distance, meta=mean_range_grouped_meta)
    return {
        "raw": raw,
        "mean": mean,
        "mean_range": mean_range,
        "mean_grouped": mean_grouped,
        "mean_range_grouped": mean_range_grouped,
    }
