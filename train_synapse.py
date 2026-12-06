import argparse
import json
from pathlib import Path
from datetime import datetime
from lib.project_paths import DEFAULT_DATA_DIR, DEFAULT_PRETRAINED_DIR
import logging
import os
import time
import random
import sys
import hashlib
import subprocess
import numpy as np

import torch
import torch.backends.cudnn as cudnn
from lib.networks import SimMPNet
from trainer import trainer_synapse
from torchsummaryX import summary
from ptflops import get_model_complexity_info




parser = argparse.ArgumentParser()

parser.add_argument('--root_path', type=str,
                    default=str(DEFAULT_DATA_DIR / 'Synapse/train_npz'), help='root dir for data')
parser.add_argument('--volume_path', type=str,
                    default=str(DEFAULT_DATA_DIR / 'Synapse/test_vol_h5'), help='root dir for validation volume data')
parser.add_argument('--dataset', type=str,
                    default='Synapse', help='experiment_name')
parser.add_argument('--list_dir', type=str,
                    default=str(DEFAULT_DATA_DIR / 'Synapse/lists/lists_Synapse'), help='list dir')
parser.add_argument('--num_classes', type=int,
                    default=9, help='output channel of network')
parser.add_argument('--max_iterations', type=int,
                    default=30000, help='maximum epoch number to train')
parser.add_argument('--max_epochs', type=int,
                    default=300, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int,
                    default=20, help='batch_size per gpu')
parser.add_argument('--n_gpu', type=int, default=1, help='total gpu')
parser.add_argument('--deterministic', type=int,  default=1,
                    help='whether use deterministic training')
parser.add_argument('--base_lr', type=float,  default=0.0001,
                    help='segmentation network learning rate') #0.001
parser.add_argument('--img_size', type=int,
                    default=256, help='input patch size of network input') #224
parser.add_argument('--seed', type=int,
                    default=2222, help='random seed')

parser.add_argument('--pretrained_dir', default=str(DEFAULT_PRETRAINED_DIR))
parser.add_argument('--output_dir', default='model_pth')
parser.add_argument('--run_dir', default=None)
parser.add_argument('--num_workers', type=int, default=8)
parser.add_argument('--synapse_topk_enabled', type=int, choices=[0,1], default=1)
parser.add_argument('--synapse_topk_size', type=int, default=5)
parser.add_argument('--synapse_topk_dice_threshold', type=float, default=75.0)
parser.add_argument('--save_last', type=int, choices=[0,1], default=1)
parser.add_argument('--max_train_batches', type=int, default=0, help='非零仅用于独立冒烟试验')
parser.add_argument('--profile', type=int, choices=[0,1], default=1)
args = parser.parse_args()


if __name__ == "__main__":
    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    
    
    dataset_name = args.dataset
    dataset_config = {
        'Synapse': {
            'root_path': args.root_path,
            'volume_path': args.volume_path,
            'list_dir': args.list_dir,
            'num_classes': args.num_classes,
            'z_spacing': 1,
        },
    }
    args.num_classes = dataset_config[dataset_name]['num_classes']
    args.root_path = dataset_config[dataset_name]['root_path']
    args.volume_path = dataset_config[dataset_name]['volume_path']
    args.z_spacing = dataset_config[dataset_name]['z_spacing']
    args.list_dir = dataset_config[dataset_name]['list_dir']
    args.is_pretrain = True

    # 固定原作者实际支持的 Synapse 模型变体和类别数；原 forward 的尺寸常量要求 256。
    if args.img_size != 256 or args.num_classes != 9 or args.n_gpu != 1:
        raise ValueError('This audited entry supports 256, 9 classes and one GPU')
    from utils.synapse_repro import validate_split, validate_topk_config
    validate_split(args, training=True)
    validate_topk_config(args.synapse_topk_enabled, args.synapse_topk_size, args.synapse_topk_dice_threshold)
    os.environ['PRETRAINED_DIR'] = args.pretrained_dir
    root = Path(args.output_dir) / 'Synapse' / 'encoder_small' / f'img_{args.img_size}' / f'batch_{args.batch_size}' / f'epochs_{args.max_epochs}' / f'lr_{args.base_lr}' / f'seed_{args.seed}'
    snapshot_path = str(Path(args.run_dir) if args.run_dir else root / (datetime.now().strftime('%Y%m%d%H%M%S') + '_' + str(os.getpid())))
    if args.max_train_batches and 'SMOKE' not in snapshot_path:
        raise ValueError('Smoke tests require a separate SMOKE run directory')
    Path(snapshot_path).mkdir(parents=True, exist_ok=False)
    # 将关键资产的身份与训练参数一并保存，方便从任意 checkpoint 回溯实验。
    def sha256_file(path):
        digest=hashlib.sha256()
        with open(path,'rb') as source:
            for chunk in iter(lambda:source.read(1024*1024),b''):
                digest.update(chunk)
        return digest.hexdigest()
    config=vars(args).copy()
    config['run_dir']=snapshot_path
    config['torch_version']=str(torch.__version__)
    config['cuda_version']=torch.version.cuda
    config['manifest_sha256']={name:sha256_file(Path(args.list_dir)/(name+'.txt')) for name in ('train','test_vol')}
    config['pretrained_sha256']=sha256_file(Path(args.pretrained_dir)/'maxxvit_rmlp_small_rw_256_sw-37e217ff.pth')
    try:
        config['git_commit']=subprocess.check_output(['git','rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):
        config['git_commit']='unavailable'
    with open(Path(snapshot_path) / 'config.json', 'w', encoding='utf-8') as handle:
        json.dump(config, handle, indent=2)
    print('Run config:', vars(args), 'Python:', sys.version, 'torch:', torch.__version__, 'CUDA:', torch.version.cuda, 'GPU:', torch.cuda.get_device_name(0), flush=True)
    net = SimMPNet(n_class=args.num_classes, img_size_s1=(args.img_size,args.img_size), img_size_s2=(224,224), model_scale='small', interpolation='bilinear')

    
    print('Model %s created, param count: %d' %
                     ('SimMPNet: ', sum([m.numel() for m in net.parameters()])))

    net = net.cuda()
   
    # 保留作者 ptflops 口径，先切换 eval 以避免 profiler 输入写入记忆库。
    if args.profile:
        net.eval()
        macs, params = get_model_complexity_info(net, (3, args.img_size, args.img_size), as_strings=True, print_per_layer_stat=False, verbose=True)
        print('Author ptflops MACs:', macs, 'Params:', params, flush=True)
        net.train()

    trainer = {'Synapse': trainer_synapse,}
    trainer[dataset_name](args, net, snapshot_path)
