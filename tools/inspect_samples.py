# -*- coding: utf-8 -*-
#
# Developed by Sandeepa Samaranayake <sandeepasamaranayake@outlook.com>

"""Visual check of image/voxel pairing and orientation on real data.

python -m tools.inspect_samples IMAGE.png MODEL.binvox OUT.png
"""
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import utils.binvox_rw


def main(image_path, binvox_path, out_path):
    image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(image_path)
    code = cv2.COLOR_BGRA2RGBA if image.shape[2] == 4 else cv2.COLOR_BGR2RGB
    with open(binvox_path, 'rb') as file:
        voxels = utils.binvox_rw.read_as_3d_array(file).data   # same reader as training
    fig = plt.figure(figsize=(12, 3))
    ax = fig.add_subplot(141)
    ax.imshow(cv2.cvtColor(image, code))
    ax.axis('off')
    for i, axis in enumerate('xyz'):
        ax = fig.add_subplot(142 + i)
        ax.imshow(voxels.max(axis=i).T, origin='lower', cmap='gray_r')
        ax.set_title(f'projected along {axis}')
    fig.savefig(out_path, dpi=150, bbox_inches='tight')


if __name__ == '__main__':
    main(*sys.argv[1:4])
