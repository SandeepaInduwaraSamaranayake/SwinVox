# -*- coding: utf-8 -*-
#
# Developed by Haozhe Xie <cshzxie@gmail.com>
# Modified  by Sandeepa Samaranayake <sandeepasamaranayake@outlook.com>

import os
from easydict import EasyDict as edict

__C                                         = edict()
cfg                                         = __C

#
# Dataset Config
#
__C.DATASETS                                = edict()
__C.DATASETS.SHAPENET                       = edict()

__C.DATASETS.SHAPENET.TAXONOMY_FILE_PATH    = './datasets/ShapeNet.json'                                                                    # for colab original json file
#__C.DATASETS.SHAPENET.TAXONOMY_FILE_PATH    = './datasets/ShapeNet_aeroplane_category.json'                                                # for colab test json file
#__C.DATASETS.SHAPENET.TAXONOMY_FILE_PATH    = '/kaggle/working/SwinVox/datasets/ShapeNet_aeroplane_category.json'                          # for kaggle airplane
#__C.DATASETS.SHAPENET.TAXONOMY_FILE_PATH    = '/kaggle/working/SwinVox/datasets/ShapeNet.json'                                             # for kaggle full


__C.DATASETS.SHAPENET.RENDERING_PATH        = '/content/ShapeNetRendering/%s/%s/rendering/%02d.png'                                         # for colab
#__C.DATASETS.SHAPENET.RENDERING_PATH        = '/kaggle/input/shapenet/ShapeNetRendering/ShapeNetRendering/%s/%s/rendering/%02d.png'        # for kaggle

__C.DATASETS.SHAPENET.VOXEL_PATH            = '/content/ShapeNetVox32/%s/%s/model.binvox'                                                   # for colab
#__C.DATASETS.SHAPENET.VOXEL_PATH            = '/kaggle/input/shapenet/ShapeNetVox32/ShapeNetVox32/%s/%s/model.binvox'                      # for kaggle


#
# Dataset
#
__C.DATASET                                 = edict()
__C.DATASET.MEAN                            = [0.485, 0.456, 0.406]                                                                          # ImageNet, RGB
__C.DATASET.STD                             = [0.229, 0.224, 0.225]
__C.DATASET.COLOR_ORDER                     = 'RGB'
__C.DATASET.TRAIN_DATASET                   = 'ShapeNet'
__C.DATASET.TEST_DATASET                    = 'ShapeNet'


#
# Common
#
__C.CONST                                   = edict()
__C.CONST.DEVICE                            = '0'
__C.CONST.RNG_SEED                          = 0
__C.CONST.IMG_W                             = 224                                                                                            # Image width for input
__C.CONST.IMG_H                             = 224                                                                                            # Image height for input
__C.CONST.BATCH_SIZE                        = 32    
__C.CONST.N_VIEWS_RENDERING                 = 1         
__C.CONST.CROP_IMG_W                        = 128       
__C.CONST.CROP_IMG_H                        = 128       
__C.CONST.NUM_WORKER                        = min(8, os.cpu_count() or 2)                                                                    # data loader processes
__C.CONST.WEIGHTS                           = './output/checkpoints/checkpoint-best.pth'


#
# Directories
#
__C.DIR                                     = edict()
__C.DIR.OUT_PATH                            = './output'
__C.DIR.RANDOM_BG_PATH                      = '/home/hzxie/Datasets/SUN2012/JPEGImages'


#
# Network
#
__C.NETWORK                                 = edict()
__C.NETWORK.LEAKY_VALUE                     = 0.2
__C.NETWORK.TCONV_USE_BIAS                  = False
__C.NETWORK.USE_REFINER                     = True
__C.NETWORK.USE_MERGER                      = True
__C.NETWORK.PRETRAINED                      = True          
__C.NETWORK.DECODER_MODE                    = 'pool'                                                                                         # 'pool' (baseline) or 'reshape' (ablation)
__C.NETWORK.ATTENTION_MODE                  = 'fixed_scale'                                                                                  # 'fixed_scale', 'spatial' (ablation), 'legacy'
__C.NETWORK.REFINER_MODE                    = 'residual'                                                                                     # 'residual' or 'legacy'

__C.NETWORK.USE_SWIN_T_MULTI_STAGE          = True
__C.NETWORK.SWIN_T_STAGES                   = [0,1,2,3]                                                                                      # Single or multiple stage(s) [0, 1, 2, 3]. -1 for only final stage
__C.NETWORK.USE_CROSS_VIEW_ATTENTION        = True
__C.NETWORK.CROSS_ATT_REDUCTION_RATIO       = 4
__C.NETWORK.ATT_SPATIAL_DOWNSAMPLE_RATIO    = 2
__C.NETWORK.CROSS_ATT_NUM_HEADS             = 4


#
# Training
#
__C.TRAIN                                   = edict()
__C.TRAIN.RESUME_TRAIN                      = False
__C.TRAIN.NUM_EPOCHS                        = 250                                                                                            # default 250
__C.TRAIN.BRIGHTNESS                        = 0.4
__C.TRAIN.CONTRAST                          = 0.4
__C.TRAIN.SATURATION                        = 0.4
__C.TRAIN.NOISE_STD                         = 0.1
__C.TRAIN.RANDOM_BG_COLOR_RANGE             = [[225, 255], [225, 255], [225, 255]]
__C.TRAIN.POLICY                            = 'adamw'                                                                                        # adamw, adam, sgd
__C.TRAIN.EPOCH_START_USE_REFINER           = 0
__C.TRAIN.EPOCH_START_USE_MERGER            = 0
__C.TRAIN.BACKBONE_LEARNING_RATE            = 1e-4                                                                                           # pretrained ResNet and Swin
__C.TRAIN.ENCODER_LEARNING_RATE             = 1e-3                                                                                           # new encoder layers
__C.TRAIN.DECODER_LEARNING_RATE             = 1e-3
__C.TRAIN.REFINER_LEARNING_RATE             = 1e-3
__C.TRAIN.MERGER_LEARNING_RATE              = 1e-4
__C.TRAIN.ENCODER_LR_MILESTONES             = [150]
__C.TRAIN.DECODER_LR_MILESTONES             = [150]
__C.TRAIN.REFINER_LR_MILESTONES             = [150]
__C.TRAIN.MERGER_LR_MILESTONES              = [150]
__C.TRAIN.WARMUP_EPOCHS                     = 5
__C.TRAIN.GRAD_CLIP                         = 1.0
__C.TRAIN.BETAS                             = (0.9, 0.999)
__C.TRAIN.MOMENTUM                          = 0.9
__C.TRAIN.GAMMA                             = 0.5
__C.TRAIN.WEIGHT_DECAY                      = 0.01
__C.TRAIN.RANDOM_FLIP                       = True                                                                                           # mirrors images, not voxels: ablate
__C.TRAIN.RANDOM_PERMUTE_RGB                = True                                                                                           # ablate
__C.TRAIN.SAVE_FREQ                         = 10                                                                                             # weights will be overwritten every save_freq epoch
__C.TRAIN.UPDATE_N_VIEWS_RENDERING          = False


#
# Speed and memory (none of these change the architecture)
#
__C.TRAIN.PRECISION                         = 'auto'                                                                                        # auto, bf16, fp16, fp32
__C.TRAIN.ACCUM_STEPS                       = 1                                                                                             # effective batch = BATCH_SIZE * ACCUM_STEPS
__C.TRAIN.GRAD_CHECKPOINT                   = False                                                                                         # less Swin memory, slower
__C.TRAIN.TF32                              = True                                                                                          # used by Ampere and newer GPUs
__C.TRAIN.COMPILE                           = False                                                                                         # torch.compile; try only after a baseline
__C.TRAIN.PREFETCH_FACTOR                   = 2                                                                                             # batches prepared ahead per worker

#
# Testing options
#
__C.TEST                                    = edict()
__C.TEST.RANDOM_BG_COLOR_RANGE              = [[240, 240], [240, 240], [240, 240]]
__C.TEST.VOXEL_THRESH                       = [0.2, 0.3, 0.4, 0.5]                                                                          # diagnostic sweep only
__C.TEST.BATCH_SIZE                         = 16                                                                                            # validation and test
__C.TEST.MEAN_FUSION                        = False                                                                                         # ignore the merger when testing
__C.TEST.EVAL_THRESH                        = 0.3                 
__C.TEST.SURFACE                            = True               
__C.TEST.SURFACE_DURING_VAL                 = False              
__C.TEST.FSCORE_TAUS                        = [0.01, 0.02]
__C.TEST.N_SURFACE_POINTS                   = 8192
__C.TEST.FSCORE_CEILING                     = False


#
# Testing (Lr_Finder Options)
#
__C.LR_FINDER                               = edict()
__C.LR_FINDER.START_LR                      = 1e-7
__C.LR_FINDER.END_LR                        = 1e-2
__C.LR_FINDER.NUM_BATCHES_TO_TEST           = 1000
__C.LR_FINDER.AVG_BETA                      = 0.98