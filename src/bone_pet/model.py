"""The paper's A, B and E regressors and the CT router, with original checkpoint keys.

The U-Net backbone is nnU-Net v1 ``Generic_UNet`` from the ``nnunet`` package (Apache-2.0),
used as an installed dependency and not distributed with BonePet.
"""

import numpy as np
import torch
from torch import nn

from nnunet.network_architecture.generic_UNet import Generic_UNet
from nnunet.network_architecture.initialization import InitWeights_He

POOL_KERNELS = [[2, 2, 2]] * 4 + [[1, 2, 2]]
CT_CLIP = (-100., 1138.)
CT_MEAN = 274.83245849609375
CT_SD = 246.35833740234375
PATCH = 64
RADII = (4, 8, 16, 32)
HALO = max(RADII)
CONTEXT_CHANNELS = 4 + 3 * len(RADII)
GRID_SAMPLE = (slice(3, None, 8), slice(2, None, 4), slice(2, None, 4))
AXIAL_SECTIONS = 8
HU_WINDOWS = ((-190., -30.), (-30., 150.), (150., 1800.))
QUANTILES = [.1, .25, .5, .75, .9]
ANATOMY_COUNT = 4
SKULL_ROUTE = 0
RAMP = (.65, .95)
MAX_CORRECTION = .85
RESIDUAL_SCALE = 6.
BACKGROUND_LIMIT_SUV = .75
BACKGROUND_HEAD_SCALE = 6.
SUV_MAX = 30.


def make_network():
    model = Generic_UNet(
        input_channels=1, base_num_features=32, num_classes=2, num_pool=5,
        num_conv_per_stage=2, feat_map_mul_on_downscale=2,
        conv_op=nn.Conv3d, norm_op=nn.InstanceNorm3d,
        norm_op_kwargs={'eps': 1e-5, 'affine': True},
        dropout_op=nn.Dropout3d, dropout_op_kwargs={'p': 0, 'inplace': True},
        nonlin=nn.LeakyReLU, nonlin_kwargs={'negative_slope': 1e-2, 'inplace': True},
        deep_supervision=True, dropout_in_localization=False,
        weightInitializer=InitWeights_He(1e-2), pool_op_kernel_sizes=POOL_KERNELS,
        conv_kernel_sizes=[[3, 3, 3]] * 6, upscale_logits=False,
        convolutional_pooling=True, convolutional_upsampling=True, max_num_features=320,
        final_nonlin=nn.Identity(),
    )
    model.do_ds = False
    return model


class BoneMetSUV30Regressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = make_network()
        self.network.seg_outputs = nn.ModuleList(
            nn.Conv3d(head.in_channels, 1, 1, bias=True) for head in self.network.seg_outputs
        )
        for head in self.network.seg_outputs:
            nn.init.zeros_(head.weight)
            nn.init.constant_(head.bias, initial_bias(1.5))

    def forward(self, inputs):
        return bounded_suv(self.network(inputs))


def head_model():
    return nn.Sequential(nn.Linear(CONTEXT_CHANNELS, 32), nn.SiLU(), nn.Linear(32, 1))


def crop(array, center, shape, fill=0):
    """A centered 3D crop with constant padding; never changes spatial scale."""
    out = np.full(shape, fill, dtype=array.dtype)
    begin = [int(c) - s // 2 for c, s in zip(center, shape)]
    lo = [max(0, b) for b in begin]
    hi = [min(n, b + s) for n, b, s in zip(array.shape, begin, shape)]
    if all(h > l for l, h in zip(lo, hi)):
        out[tuple(slice(l-b, h-b) for l,h,b in zip(lo,hi,begin))] = array[tuple(slice(l,h) for l,h in zip(lo,hi))]
    return out


def starts(length,patch):
    final=max(0,length-patch)
    return sorted(set(list(range(0,final+1,patch//2))+[final]))


def bounded_suv(logits):
    return SUV_MAX * logits.float().sigmoid()


def initial_bias(suv=1.5):
    if not 0. < suv < SUV_MAX:
        raise ValueError('Initial SUV must lie strictly inside the fixed range')
    return float(np.log(suv / (SUV_MAX - suv)))


def hu_input(ct):
    v = np.asarray(ct, dtype=np.float32)
    return ((np.clip(v,*CT_CLIP)-CT_MEAN)/CT_SD)[None]


class BoneMetCTSource:
    def __init__(self, ct): self.ct = ct

    def model_input(self, center, patch):
        return hu_input(crop(self.ct, center, (patch,)*3, -1024))


class MultiscaleCTSource(BoneMetCTSource):
    """Read a CT halo outside each inference tile for physical attenuation context."""

    def model_input(self, center, width):
        halo = crop(self.ct, center, (width + 2 * HALO,) * 3, -1024)
        inner = (slice(HALO, HALO + width),) * 3
        stack = np.empty((1 + CONTEXT_CHANNELS, width, width, width), dtype=np.float32)
        stack[0] = hu_input(halo[inner])[0]
        stack[1] = halo[inner].astype(np.float32).clip(-1024.,2500.) / 1000.
        for axis, (point, size) in enumerate(zip(center, self.ct.shape, strict=True)):
            loc = (np.arange(width,dtype=np.float32)+point-width//2)/max(size-1,1)
            shape = [1,1,1]
            shape[axis] = width
            stack[2+axis] = loc.clip(0.,1.).reshape(shape)
        for index, radius in enumerate(RADII):
            fields = stack[5+3*index : 8+3*index]
            fields.fill(0.)
            for axis in range(3):
                for shift in (-radius, radius):
                    region = list(inner)
                    region[axis] = slice(HALO+shift, HALO+shift+width)
                    field = halo[tuple(region)]
                    fields[0] += field.clip(-1024.,2500.) / 6000.
                    fields[1] += field < -180.
                    fields[2] += field > 180.
            fields[1:] /= 6.
        return stack


def raw_ct_features(ct):
    assert ct.ndim == 3
    sampled = np.asarray(ct[GRID_SAMPLE])
    assert sampled.shape[0] >= AXIAL_SECTIONS
    features = list(np.log1p(ct.shape))
    for section in np.array_split(sampled, AXIAL_SECTIONS, axis=0):
        for lower, upper in HU_WINDOWS:
            values = section[(section >= lower) & (section < upper)]
            features.append(values.size / section.size)
            normalized = (values.astype(np.float32) - lower) / (upper - lower)
            features.extend(np.quantile(normalized, QUANTILES) if values.size else np.zeros(len(QUANTILES)))
    return features


def expand_heads(model, expert_count, router_count):
    heads = nn.ModuleList()
    for prior in model.network.seg_outputs:
        assert prior.out_channels == 1
        layer = nn.Conv3d(prior.in_channels, router_count + expert_count, 1, bias=True)
        with torch.no_grad():
            layer.weight[:router_count].zero_()
            layer.bias[:router_count].zero_()
            layer.weight[router_count:].copy_(prior.weight.expand_as(layer.weight[router_count:]))
            layer.bias[router_count:].copy_(prior.bias.expand_as(layer.bias[router_count:]))
        heads.append(layer)
    model.network.seg_outputs = heads


def support_ramp(probability, start, stop):
    x = ((probability-start)/(stop-start)).clamp(0.,1.)
    return x.square()*(3.-2.*x)


class ScanTiles(nn.Module):
    def __init__(self, model, shift):
        super().__init__()
        self.model, self.shift = model, shift

    def forward(self, ct):
        return self.model(ct, self.shift.expand(ct.shape[0]))


class TwoExpertCranialMoE(nn.Module):
    def exam_shift(self, features):
        scaled = ((features.float() - self.context_center) / self.context_scale).clamp(-6.,6.)
        head = self.background.network.seg_outputs[0].context_shift
        return self.max_shift * head(scaled).float().squeeze(1).tanh()

    @torch.inference_mode()
    def for_scan(self, ct):
        features = self.context_center.new_tensor(raw_ct_features(ct))[None]
        # Match the float32 exam-head computation used during training.
        shift = self.exam_shift(features)
        return ScanTiles(self, shift)

    def __init__(self, features, max_shift, hidden, background=None, elevated=None, router=None):
        super().__init__()
        self.background = background if background is not None else BoneMetSUV30Regressor()
        self.elevated = elevated if elevated is not None else BoneMetSUV30Regressor()
        self.router = router if router is not None else BoneMetSUV30Regressor()
        self.routes = ANATOMY_COUNT - 1
        expand_heads(self.background, self.routes, 0)
        expand_heads(self.elevated, self.routes, ANATOMY_COUNT)
        self.max_shift = max_shift
        self.register_buffer('context_center', torch.zeros(features))
        self.register_buffer('context_scale', torch.ones(features))
        head = self.background.network.seg_outputs[0]
        head.context_shift = nn.Linear(features, 1)
        head.multiscale_background = nn.Sequential(nn.Conv3d(CONTEXT_CHANNELS + self.routes, hidden, 1),
                                                  nn.SiLU(), nn.Conv3d(hidden, self.routes, 1))
        head.cranial_support = head_model()
        head.cranial_residual = nn.Sequential(nn.Conv3d(CONTEXT_CHANNELS + 3, 16, 1),
                                             nn.SiLU(), nn.Conv3d(16, 1, 1))
        for layer in (head.context_shift, head.multiscale_background[-1], head.cranial_residual[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def fuse(self, context, anatomy, uptake, background, elevated, support_logits):
        high_weight = uptake.sigmoid()
        probabilities = anatomy[:, 1:].softmax(dim=1)
        output = (probabilities * torch.lerp(background, elevated, high_weight)).sum(1, keepdim=True).clamp(0., 30.)
        low_route = 1. - high_weight[:, SKULL_ROUTE:SKULL_ROUTE + 1]
        skull_background = background[:, SKULL_ROUTE:SKULL_ROUTE + 1]
        information = torch.cat((context, skull_background / 3., output / 3., low_route), dim=1)
        head = self.background.network.seg_outputs[0]
        residual = MAX_CORRECTION * (RESIDUAL_SCALE * head.cranial_residual(information).float()).tanh()
        supported = support_ramp(support_logits.detach().sigmoid(), *RAMP)
        correction = supported * low_route * ((2. - output) / .25).sigmoid() * residual
        return (output + correction).clamp(0., 30.), correction

    def components(self, tiles, shift):
        ct, context = tiles[:, :1].contiguous(), tiles[:, 1:]
        background = bounded_suv(self.background.network(ct))
        raw = self.elevated.network(ct).float()
        anatomy, elevated = raw.split((ANATOMY_COUNT, self.routes), dim=1)
        elevated = bounded_suv(elevated)
        uptake = self.router.network(ct).float().expand(-1, self.routes, -1, -1, -1)
        background = (background + shift[:, None, None, None, None]).clamp(0., 30.)
        head = self.background.network.seg_outputs[0]
        delta = BACKGROUND_LIMIT_SUV * (BACKGROUND_HEAD_SCALE * head.multiscale_background(
            torch.cat((context, background / 3.), dim=1)).float()).tanh()
        background = (background + delta).clamp(0., 30.)
        with torch.autocast(context.device.type, enabled=False):
            support = head.cranial_support(context.float().movedim(1, -1)).movedim(-1, 1)
        prediction, correction = self.fuse(context, anatomy, uptake, background, elevated, support)
        return prediction, anatomy, uptake, background, elevated, support, correction

    def forward(self, tiles, shift):
        return self.components(tiles, shift)[0]
