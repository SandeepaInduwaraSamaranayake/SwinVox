#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Developed by Haozhe Xie <cshzxie@gmail.com>
# Modified by Sandeepa Samaranayake <sandeepasamaranayake@outlook.com>

import ast
import json
import logging
import matplotlib
import os
import sys
# Fix problem: no $DISPLAY environment variable
matplotlib.use('Agg')

from argparse import ArgumentParser
from pprint import pprint

import utils.checkpoint
from config import cfg
from core.train import train_net
from core.test import test_net
from utils.lr_finder import find_lr
from utils.optuna_tune import optuna_tune


def get_args_from_command_line():
    parser = ArgumentParser(description='Parser of Runner of SwinVox')
    parser.add_argument('--gpu',
                        dest='gpu_id',
                        help='GPU device id to use [cuda0]',
                        default=cfg.CONST.DEVICE,
                        type=str)
    parser.add_argument('--rand', dest='randomize', help='Randomize (do not use a fixed seed)', action='store_true')
    parser.add_argument('--test', dest='test', help='Test neural networks', action='store_true')
    parser.add_argument('--batch-size',
                        dest='batch_size',
                        help='name of the net',
                        default=None,
                        type=int)
    parser.add_argument('--epoch', dest='epoch', help='number of epoches', default=None, type=int)
    parser.add_argument('--weights', dest='weights', help='Initialize network from the weights file', default=None)
    parser.add_argument('--out', dest='out_path', help='Set output path', default=None)
    parser.add_argument('--lr_find', 
                        dest='lr_find', 
                        help='Run Learning Rate Finder', 
                        action='store_true')
    parser.add_argument('--optuna_tune', 
                        dest='optuna_tune', 
                        help='Run Optuna hyperparameter tuning', 
                        action='store_true')
    parser.add_argument('--split', choices=['val', 'test'], default='test', help='Split used with --test')
    parser.add_argument('--views', type=int, default=None, help='Number of input views')
    parser.add_argument('--config-file', help='JSON file of {"SECTION.KEY": value} overrides')
    parser.add_argument('--set', nargs='*', default=[], metavar='SECTION.KEY=VALUE', help='Config overrides')
    args = parser.parse_args()
    return args


def apply_overrides(args):
    overrides = {}
    if args.config_file:
        with open(args.config_file, encoding='utf-8') as file:
            overrides.update(json.load(file))
    for item in args.set:
        key, text = item.split('=', 1)
        try:
            overrides[key] = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            overrides[key] = text
    for key, value in overrides.items():
        *path, leaf = key.split('.')
        node = cfg
        for part in path:
            node = node[part]
        if leaf not in node:
            raise KeyError(f'Unknown config key {key}')
        node[leaf] = value


def main():
    # Get args from command line
    args = get_args_from_command_line()

    if args.gpu_id is not None:
        cfg.CONST.DEVICE = args.gpu_id
    apply_overrides(args)
    if args.randomize:
        cfg.CONST.RNG_SEED = int.from_bytes(os.urandom(4), 'little')
    utils.checkpoint.seed_everything(cfg.CONST.RNG_SEED)
    if args.views is not None:
        cfg.CONST.N_VIEWS_RENDERING = args.views
    if args.batch_size is not None:
        cfg.CONST.BATCH_SIZE = args.batch_size
    if args.epoch is not None:
        cfg.TRAIN.NUM_EPOCHS = args.epoch
    if args.out_path is not None:
        cfg.DIR.OUT_PATH = args.out_path
    if args.weights is not None:
        cfg.CONST.WEIGHTS = args.weights
        if not args.test:
            cfg.TRAIN.RESUME_TRAIN = True

    # Set GPU to use
    if type(cfg.CONST.DEVICE) == str:
        os.environ["CUDA_VISIBLE_DEVICES"] = cfg.CONST.DEVICE

    if args.lr_find:
        find_lr(cfg) # Call the LR finder function
        logging.info('Then run normal training without the --lr_find flag.')
        sys.exit(0) # Exit after finding LR, user needs to manually update config

    if args.optuna_tune:
        optuna_tune(cfg)
        logging.info('Then train with --config-file <out>/best_params.json.')
        sys.exit(0)

    # Print config
    print('Use config:')
    pprint(cfg)

    # Start train/test process
    if not args.test:
        train_net(cfg)
    else:
        if 'WEIGHTS' in cfg.CONST and os.path.exists(cfg.CONST.WEIGHTS):
            test_net(cfg, output_dir=cfg.DIR.OUT_PATH, split=args.split)
        else:
            logging.error('Please specify the file path of checkpoint.')
            sys.exit(2)


if __name__ == '__main__':
    # Check python version
    if sys.version_info < (3, 0):
        raise Exception("Please follow the installation instruction on 'https://github.com/SandeepaInduwaraSamaranayake/SwinVox'")

    # Setup logger
    logging.basicConfig(format='[%(levelname)s] %(asctime)s %(message)s', level=logging.INFO, force=True)

    main()
