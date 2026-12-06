import dask.array as da
from dask_image.ndfilters import gaussian_filter
from dask_image.ndinterp import affine_transform, rotate
import numpy as np
from typing import Optional

def generate_image(dim: int, hor_radius: int, ver_radius: int, hor_sigma: int, ver_sigma: int, noise_min: int, noise_max: int, seed: Optional[int] = None) -> da.Array:
    rng = da.random.default_rng(seed)
    image = rng.standard_normal(size=(dim, dim))
    image = gaussian_filter(image, sigma=(ver_sigma, hor_sigma))
    image_min = image.min()
    image_max = image.max()
    image = (image - image_min) / (image_max - image_min)
    image = image * (noise_max - noise_min) + noise_min
    centre = (dim - 1) / 2
    rows = da.arange(dim, chunks=image.chunks[0])[:, None]
    cols = da.arange(dim, chunks=image.chunks[1])[None, :]
    inside = ((cols - centre) / hor_radius) ** 2 + ((rows - centre) / ver_radius) ** 2 <= 1
    image = da.where(inside, image, 0).astype(np.uint8)
    return image

def _centred_affine(image: da.Array, matrix: np.ndarray, out_dim: int) -> da.Array:
    in_centre = np.full(2, (image.shape[0] - 1) / 2)
    out_centre = np.full(2, (out_dim - 1) / 2)
    offset = in_centre - matrix @ out_centre
    return affine_transform(image, matrix, offset=offset, output_shape=(out_dim, out_dim), order=1)

def rotate_and_scale(image: da.Array, rotation: float, out_dim: int) -> da.Array:
    in_dim = image.shape[0]
    out_dtype = image.dtype
    image = image.astype(np.float64)

    image = rotate(image, rotation, reshape=False, order=1)

    scale = out_dim / in_dim
    if scale < 1:
        image = gaussian_filter(image, sigma=(1 / scale - 1) / 2)
    image = _centred_affine(image, np.eye(2) / scale, out_dim)

    if np.issubdtype(out_dtype, np.integer):
        info = np.iinfo(out_dtype)
        image = image.round().clip(info.min, info.max)
    return image.astype(out_dtype)
