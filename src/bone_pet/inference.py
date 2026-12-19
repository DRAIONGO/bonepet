"""Load one BonePet checkpoint and perform CT-only sliding-window inference."""

from itertools import product

import numpy as np
import torch

from .model import PATCH, BoneMetCTSource, BoneMetSUV30Regressor, MultiscaleCTSource, TwoExpertCranialMoE, starts

ARMS = ('A', 'B', 'E')
SEED = 21


def setup_device(device):
    device = torch.device(device)
    torch.set_num_threads(2)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        torch.cuda.manual_seed(SEED)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(SEED)
    return device


def make_model(arm):
    if arm == 'E':
        return TwoExpertCranialMoE(features=147, max_shift=.6, hidden=16)
    if arm in ('A', 'B'):
        return BoneMetSUV30Regressor()
    raise ValueError(f'Unknown model {arm!r}')


def read_checkpoint(path):
    return torch.load(path, weights_only=True, map_location='cpu', mmap=True)


def load_model(path, arm=None, device='cpu'):
    checkpoint = read_checkpoint(path)
    stated = checkpoint.get('arm')
    if arm is None:
        arm = stated
    if arm not in ARMS or stated is not None and stated != arm:
        raise ValueError('Specify the matching arm A, B or E for this checkpoint')
    model = make_model(arm)
    model.load_state_dict(checkpoint['model'], strict=True)
    return model.to(device).eval()


def load_router(path, device='cpu'):
    """Load the frozen CT router (CT-derived high-uptake score; BaseUNet architecture)."""
    checkpoint = read_checkpoint(path)
    if checkpoint.get('arm') != 'router':
        raise ValueError('Expected the CT router checkpoint')
    router = make_model('B').network
    router.load_state_dict(checkpoint['model'], strict=True)
    return router.to(device).eval()


@torch.inference_mode()
def predict(model, ct, *, device='cpu', batch_size=4, router=False, router_support=None):
    """Predict on the entire 3 mm RAS CT grid stored in ZYX order."""
    if ct.ndim != 3 or min(ct.shape) < 1 or batch_size < 1:
        raise ValueError('Expected a nonempty 3D CT and positive tile batch size')
    if router_support is not None and (not router or router_support.shape != ct.shape):
        raise ValueError('Support is only used for scoring the router within CT-derived bone')
    model.eval()
    device = torch.device(device)
    if isinstance(model, TwoExpertCranialMoE):
        if ct[3::8].shape[0] < 8 or min(ct.shape[1:]) < 3:
            raise ValueError('CT is too small for the pretrained scan-context features')
        source = MultiscaleCTSource(ct)
        tiles = model.for_scan(ct)
    else:
        source = BoneMetCTSource(ct)
        tiles = torch.nn.Sequential(model, torch.nn.Sigmoid()).eval() if router else model

    shape = ct.shape
    acc = np.zeros(shape, dtype=np.float32)
    norm = np.zeros(shape, dtype=np.float32)
    gaussian = np.exp(-.5 * ((np.arange(PATCH) - (PATCH - 1) / 2) / (PATCH / 4)) ** 2).astype(np.float32)
    weights_2d = gaussian[:, None] * gaussian[None, :]
    weights = gaussian[:, None, None] * weights_2d[None]
    windows, positions = [], []

    def flush():
        tensor = torch.from_numpy(np.stack(windows)).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            estimates = tiles(tensor).float().cpu().numpy()[:, 0]
        for values, pos in zip(estimates, positions, strict=True):
            sizes = [min(PATCH, length - start) for length, start in zip(shape, pos, strict=True)]
            region = tuple(slice(start, start + size) for start, size in zip(pos, sizes, strict=True))
            portion = tuple(slice(0, size) for size in sizes)
            acc[region] += values[portion] * weights[portion]
            norm[region] += weights[portion]
        windows.clear()
        positions.clear()

    for pos in product(*(starts(length, PATCH) for length in shape)):
        if router_support is not None:
            region = tuple(slice(start, start + PATCH) for start in pos)
            if not router_support[region].any():
                continue
        center = tuple(start + PATCH // 2 for start in pos)
        windows.append(source.model_input(center, PATCH))
        positions.append(pos)
        if len(windows) == batch_size:
            flush()
    if windows:
        flush()
    if router_support is None:
        acc /= norm
    else:
        acc[router_support] /= norm[router_support]
        acc[~router_support] = 0.
    if not np.isfinite(acc).all():
        raise ValueError('Nonfinite model output')
    np.clip(acc, 0., 1. if router else 30., out=acc)
    return acc if router else acc.astype(np.float16)
