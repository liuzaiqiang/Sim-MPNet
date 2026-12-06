"""显式 checkpoint 测试入口：从权重同目录恢复训练配置，严格加载模型。"""
import argparse
import json
import logging
from pathlib import Path
from datetime import datetime
import os
import torch
from lib.networks import SimMPNet
from lib.project_paths import DEFAULT_DATA_DIR
from utils.synapse_repro import evaluate, validate_split

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--volume_path', default=None)
    parser.add_argument('--list_dir', default=None)
    parser.add_argument('--img_size', type=int, default=None)
    parser.add_argument('--save_png', type=int, choices=[0,1], default=1)
    parser.add_argument('--save_nifti', type=int, choices=[0,1], default=0)
    args=parser.parse_args()
    checkpoint=Path(args.checkpoint).resolve(strict=True)
    config_path=checkpoint.parent/'config.json'
    config=json.loads(config_path.read_text()) if config_path.is_file() else {}
    args.img_size=args.img_size or config.get('img_size',256)
    if args.img_size!=256:
        raise ValueError('Only original 256 input is supported')
    args.volume_path=args.volume_path or config.get('volume_path',str(DEFAULT_DATA_DIR/'Synapse/test_vol_h5'))
    args.list_dir=args.list_dir or config.get('list_dir',str(DEFAULT_DATA_DIR/'Synapse/lists/lists_Synapse'))
    validate_split(args)
    output=checkpoint.parent/(f'test_{datetime.now():%Y%m%d%H%M%S}_{os.getpid()}')
    output.mkdir()
    logging.basicConfig(level=logging.INFO,handlers=[logging.FileHandler(output/'test.log'),logging.StreamHandler()])
    logging.info('checkpoint=%s config=%s args=%s',checkpoint,config,args)
    model=SimMPNet(n_class=9,img_size_s1=(256,256),img_size_s2=(224,224),model_scale='small',use_pretrain=False).cuda()
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
    logging.info('Strict checkpoint loading succeeded')
    metrics=evaluate(args,model,full=True,output=output)
    (output/'summary.json').write_text(json.dumps(metrics,indent=2))
if __name__=='__main__':
    main()
