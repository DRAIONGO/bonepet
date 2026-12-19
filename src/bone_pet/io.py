"""Private, atomic output and portable NIfTI I/O."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
from nibabel.processing import resample_to_output
import numpy as np


GRID = (3., 3., 3.)


def digest(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


@contextmanager
def staging_file(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.parent / 'tmp'
    temporary.mkdir(exist_ok=True, mode=0o700)
    if temporary.is_symlink() or temporary.stat().st_uid != os.getuid() or temporary.stat().st_mode & 0o077:
        raise PermissionError(f'Expected a user-owned private tmp directory at {temporary}')
    with TemporaryDirectory(dir=temporary) as directory:
        output = Path(directory) / path.name
        yield output
        output.chmod(0o600)
        output.replace(path)


def write_json(path, payload):
    with staging_file(path) as staged:
        staged.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def load_nifti(path):
    image = nib.load(path)
    if len(image.shape) != 3 or min(image.shape) < 2 or not np.isfinite(image.affine).all():
        raise ValueError(f'Expected a three-dimensional NIfTI with valid geometry: {path}')
    if abs(np.linalg.det(image.affine[:3, :3])) < 1e-7:
        raise ValueError(f'Singular NIfTI affine: {path}')
    return image


def ct_grid(image):
    xyz = image.get_fdata(dtype=np.float32, caching='unchanged')
    if not np.isfinite(xyz).all():
        raise ValueError('CT contains nonfinite values')
    if xyz.min() > -100 or xyz.max() < 200:
        raise ValueError('CT intensities do not span air and bone in HU')
    matrix = np.asarray(image.affine)
    if not np.allclose(matrix[:3, :3], np.diag(GRID), atol=1e-5, rtol=0):
        image = resample_to_output(nib.Nifti1Image(xyz, matrix), GRID, order=1, cval=-1024.)
        xyz = np.asarray(image.dataobj)
    zyx = np.ascontiguousarray(np.rint(xyz.T).clip(-32768, 32767), dtype=np.int16)
    return zyx, np.asarray(image.affine)


def save_nifti(path, volume, affine):
    image = nib.Nifti1Image(np.asarray(volume.T, dtype=np.float32), affine)
    image.header.set_xyzt_units('mm')
    image.set_qform(affine, code='scanner')
    image.set_sform(affine, code='scanner')
    with staging_file(path) as staged:
        nib.save(image, str(staged))
