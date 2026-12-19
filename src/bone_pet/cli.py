"""BonePet command-line inference: CT NIfTI in, 3 mm SUV (or CT-derived score) NIfTI out."""

from argparse import ArgumentParser
import os
from pathlib import Path

from . import __version__
from .inference import ARMS, load_model, load_router, predict, setup_device
from .io import ct_grid, load_nifti, save_nifti


def parser():
    command = ArgumentParser(prog='bonepet', description=__doc__)
    command.add_argument('--version', action='version', version=f'BonePet {__version__}')
    sub = command.add_subparsers(dest='operation', required=True)

    infer = sub.add_parser('infer', help='Produce a 3 mm SUV NIfTI from a CT NIfTI and one model checkpoint')
    infer.add_argument('--ct', required=True, type=Path)
    infer.add_argument('--checkpoint', type=Path, required=True)
    infer.add_argument('--arm', choices=ARMS)
    infer.add_argument('--out', type=Path, required=True)
    infer.add_argument('--device', default='cpu')
    infer.add_argument('--tile-batch', type=int, default=4)

    score = sub.add_parser('score', help='Produce a 3 mm CT-derived high-uptake score NIfTI with the frozen CT router')
    score.add_argument('--ct', required=True, type=Path)
    score.add_argument('--checkpoint', type=Path, required=True)
    score.add_argument('--out', type=Path, required=True)
    score.add_argument('--device', default='cpu')
    score.add_argument('--tile-batch', type=int, default=4)
    return command


def main():
    os.umask(0o077)
    command = parser()
    args = command.parse_args()
    if not str(args.out).endswith(('.nii', '.nii.gz')):
        command.error('Output must end in .nii or .nii.gz')
    if args.out.resolve() == args.ct.resolve():
        command.error('Use a different path from the source CT')
    device = setup_device(args.device)
    ct, affine = ct_grid(load_nifti(args.ct))
    if args.operation == 'infer':
        model = load_model(args.checkpoint, args.arm, device)
        volume = predict(model, ct, device=device, batch_size=args.tile_batch)
    else:
        router = load_router(args.checkpoint, device)
        volume = predict(router, ct, device=device, batch_size=args.tile_batch, router=True)
    save_nifti(args.out, volume, affine)
    print(args.out, flush=True)


if __name__ == '__main__':
    main()
