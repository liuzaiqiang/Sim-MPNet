"""Synapse 科研评估：沿用作者 Dice、HD95、Jaccard、ASSD 空类规则。
逐病例 3D 评价；不添加独立验证病例，不将测试结果称为无偏模型选择。
"""
import csv
import logging
import math
import os
from pathlib import Path
from decimal import Decimal
import numpy as np
import torch
from torch.utils.data import DataLoader
from utils.dataset_synapse import Synapse_dataset
from utils.utils import val_single_volume, test_single_volume

ORGANS = ("Aorta","GB","KL","KR","Liver","PC","SP","SM")

def validate_topk_config(enabled, topk, threshold_percent):
    if enabled not in (0,1) or topk < 1 or not math.isfinite(threshold_percent) or not 0 <= threshold_percent <= 100:
        raise ValueError("Invalid Top-N parameters")

def should_enter_topk(dice, board, n, threshold):
    # 使用未四舍五入的 Dice 比较；同分时优先保留较早轮次。
    return math.isfinite(dice) and Decimal(str(dice))*100 >= Decimal(str(threshold)) and (len(board)<n or dice>min(x['rank_dice'] for x in board))

def validate_split(args, training=False):
    # 与 EMCAD 共享原始清单；不创建随机划分，也不复制数据。
    test = (Path(args.list_dir)/'test_vol.txt').read_text().split()
    if len(test)!=12 or len(set(test))!=12:
        raise ValueError("Expected exactly 12 unique test cases")
    for name in test:
        if not (Path(args.volume_path)/(name+'.npy.h5')).is_file():
            raise FileNotFoundError(name)
    if training:
        train = (Path(args.list_dir)/'train.txt').read_text().split()
        cases = {name.split('_slice')[0] for name in train}
        if len(cases)!=18 or cases.intersection(test) or len(train)!=len(set(train)):
            raise ValueError(f"Expected 18 disjoint train cases, got {cases}")
        for name in train:
            if not (Path(args.root_path)/(name+'.npz')).is_file():
                raise FileNotFoundError(name)

def evaluate(args, model, full=False, output=None):
    # 使用 num_workers=0 避免反复启动整病例加载进程、共享内存与句柄累积。
    # inference_mode 配合 DMW-LA 的 training 门控；结束时恢复进入前的模型状态。
    dataset = Synapse_dataset(args.volume_path, args.list_dir, 'test_vol', nclass=9)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, generator=torch.Generator().manual_seed(0))
    was_training = model.training
    model.eval()
    rows = []
    values = []
    try:
        with torch.no_grad():
            for batch in loader:
                case = batch['case_name'][0]
                kw = dict(classes=9, patch_size=[args.img_size]*2, case=case)
                if full:
                    metrics, prediction = test_single_volume(batch['image'], batch['label'], model, **kw)
                    image = batch['image'][0].numpy()
                    gt = batch['label'][0].numpy()
                    for i, (organ, metric) in enumerate(zip(ORGANS, metrics), 1):
                        pred_mask, gt_mask = prediction==i, gt==i
                        tp = int(np.count_nonzero(pred_mask & gt_mask))
                        fp = int(np.count_nonzero(pred_mask & ~gt_mask))
                        fn = int(np.count_nonzero(~pred_mask & gt_mask))
                        tn = int(gt_mask.size-tp-fp-fn)
                        ratio = lambda a,b: a/b if b else float('nan')
                        row = [case, organ, *map(float,metric), ratio(tp,tp+fp),ratio(tp,tp+fn),ratio(tn,tn+fp),tp,fp,fn,tn]
                        rows.append(row)
                        logging.info('case=%s organ=%s Dice=%.5f HD95=%.5f IoU=%.5f ASSD=%.5f precision=%.5f recall=%.5f specificity=%.5f TP=%d FP=%d FN=%d TN=%d', *row)
                    logging.info('case=%s average Dice/HD95/IoU/ASSD=%s',case,np.mean(metrics,axis=0))
                    if output:
                        np.savez_compressed(Path(output)/(case+'.npz'), image=image, gt=gt, prediction=prediction)
                        if getattr(args,'save_png',False) or getattr(args,'save_nifti',False):
                            from utils.synapse_exports import export_case
                            export_case(output,case,image,gt,prediction,args.save_png,args.save_nifti)
                else:
                    metrics = val_single_volume(batch['image'], batch['label'], model, **kw)
                values.append(metrics)
    finally:
        model.train(was_training)
    if len(values)!=12:
        raise RuntimeError("Incomplete 12-case evaluation")
    per_class = np.asarray(values).mean(axis=0)
    result = {'cases':len(values), 'mean_dice':float(per_class[:,0].mean() if full else per_class.mean())}
    if full:
        result.update(mean_hd95=float(per_class[:,1].mean()), per_class=per_class.tolist())
        for name, metric in zip(ORGANS,per_class):
            logging.info('organ=%s mean Dice/HD95/IoU/ASSD=%s',name,metric)
        logging.info('overall Dice/HD95/IoU/ASSD=%s',per_class.mean(axis=0))
        if output:
            with open(Path(output)/'per_sample.csv','w',newline='') as f:
                writer=csv.writer(f)
                writer.writerow(['case','organ','dice','hd95','iou','assd','precision','recall','specificity','tp','fp','fn','tn'])
                writer.writerows(rows)
    return result

def checkpoint_name(epoch, metrics):
    # 文件名中的 Dice 为百分数，HD95 保留作者体素网格距离口径。
    if metrics['cases']!=12 or len(metrics['per_class'])!=8:
        raise ValueError('Incomplete metrics')
    tail = '_'.join(f'{organ}{v[0]*100:.2f}' for organ,v in zip(ORGANS,metrics['per_class']))
    return f"epoch_{epoch:03d}_dice_{metrics['mean_dice']*100:.2f}_hd95_{metrics['mean_hd95']:.2f}_{tail}.pth"

def atomic_save(state, path):
    # 先写临时文件，写入成功后原子重命名，避免中断时留下貌似完整的权重。
    temp = str(path)+'.tmp'
    torch.save(state,temp)
    os.replace(temp,path)
