import argparse
import logging
import os
import random
import sys
import time
import numpy as np
from tqdm import tqdm

import sys
import torch
import torch.nn as nn
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from torchvision import transforms
from torch.cuda.amp import GradScaler, autocast

from utils.utils import powerset
from utils.utils import one_hot_encoder
from utils.utils import DiceLoss
from utils.utils import val_single_volume
from utils.dataset_synapse import Synapse_dataset, RandomGenerator
from utils.synapse_repro import evaluate, should_enter_topk, checkpoint_name, atomic_save
import json
            
def inference(args, model, best_performance):
    db_test = Synapse_dataset(base_dir=args.volume_path, split="test_vol", list_dir=args.list_dir, nclass=args.num_classes)
    
    testloader = DataLoader(db_test, batch_size=1, shuffle=False, num_workers=1)
    logging.info("{} test iterations per epoch".format(len(testloader)))
    model.eval()
    metric_list = 0.0
    for i_batch, sampled_batch in tqdm(enumerate(testloader)):
        h, w = sampled_batch["image"].size()[2:]
        image, label, case_name = sampled_batch["image"], sampled_batch["label"], sampled_batch['case_name'][0]
        metric_i = val_single_volume(image, label, model, classes=args.num_classes, patch_size=[args.img_size, args.img_size],
                                      case=case_name, z_spacing=args.z_spacing)
        metric_list += np.array(metric_i)
    metric_list = metric_list / len(db_test)
    performance = np.mean(metric_list, axis=0)
    logging.info('Testing performance in val model: mean_dice : %f, best_dice : %f' % (performance, best_performance))
    return performance

def trainer_synapse(args, model, snapshot_path):
    logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size * args.n_gpu
        
    db_train = Synapse_dataset(base_dir=args.root_path, list_dir=args.list_dir, split="train", nclass=args.num_classes,
                               transform=transforms.Compose(
                                   [RandomGenerator(output_size=[args.img_size, args.img_size])]))
    print("The length of train set is: {}".format(len(db_train)))

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    trainloader = DataLoader(db_train, batch_size=batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True,
                             worker_init_fn=worker_init_fn)
    if args.n_gpu > 1:
        model = nn.DataParallel(model)
    model.train()
    ce_loss = CrossEntropyLoss()
    dice_loss = DiceLoss(num_classes)

    #optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    optimizer = optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.0001)
    writer = SummaryWriter(snapshot_path + '/log')
    iter_num = 0
    max_epoch = args.max_epochs
    max_iterations = args.max_epochs * len(trainloader)
    logging.info("{} iterations per epoch. {} max iterations ".format(len(trainloader), max_iterations))
    best_performance = 0.0
    iterator = tqdm(range(max_epoch), ncols=70)
    
    l = [0, 1, 2, 3]
    ss = [x for x in powerset(l)]
    print(ss)
    current_loss = 0.0
    previous_loss = 0.0
    board = []
    for epoch_num in iterator:
        # 验证结束必须恢复 train，保证 BN 与记忆库按照作者训练逻辑更新。
        model.train()
        epoch_start = time.monotonic()
        loss_sum, batches = 0.0, 0
        for i_batch, sampled_batch in enumerate(trainloader):
            image_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            image_batch, label_batch = image_batch.cuda(), label_batch.cuda()
            P = model(image_batch)            
            loss = 0.0
            lc1, lc2 = 0.3, 0.7 #0.3, 0.7
            #print(label_batch.shape)
          
            for s in ss:
                iout = 0.0
                #print(s)
                if(s==[]):
                    continue
                for idx in range(len(s)):
                    iout += P[s[idx]]
                loss_ce = ce_loss(iout, label_batch[:].long())
                loss_dice = dice_loss(iout, label_batch, softmax=True)
                loss += (lc1 * loss_ce + lc2 * loss_dice)
           
            # 有限值检查避免 NaN loss 污染整个后续记忆库及优化器状态。
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at epoch {epoch_num+1}, batch {i_batch}')
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            #W-LD
            with torch.no_grad():
                if epoch_num == 100 :
                    previous_loss = loss.item()
                if epoch_num > 100 :
                    current_loss = loss.item()
                    diff_loss = previous_loss - current_loss
                    a = (-0.5 * diff_loss + 0.5) * 100
                    a = int(a)
                    if a < 25 or a > 75 :
                        a = 50
                    model.k.fill_(a)  # 保持共享 Parameter 的设备、dtype 与对象身份
                    previous_loss = current_loss
            
            #lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9 # we did not use this
            lr_ = base_lr
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_

            iter_num = iter_num + 1
            loss_sum += loss.item()
            batches += 1
            if args.max_train_batches and batches >= args.max_train_batches:
                break
        epoch = epoch_num + 1
        # 每轮仅计算病例级 Dice；入榜和末轮才重新推理并计算作者完整指标。
        fast = evaluate(args, model, full=False)
        dice = fast['mean_dice']
        writer.add_scalar('epoch/loss', loss_sum / batches, epoch)
        writer.add_scalar('epoch/test_dice', dice, epoch)
        logging.info('epoch=%d loss=%.6f lr=%g dice=%.4f%% seconds=%.2f', epoch, loss_sum / batches, base_lr, dice*100, time.monotonic()-epoch_start)
        enter = args.synapse_topk_enabled and should_enter_topk(dice, board, args.synapse_topk_size, args.synapse_topk_dice_threshold)
        last = args.save_last and epoch == max_epoch
        best = not args.synapse_topk_enabled and (epoch == 1 or dice > best_performance)
        if enter or last or best:
            full = evaluate(args, model, full=True)
            if not np.isclose(dice, full['mean_dice'], atol=1e-8):
                raise RuntimeError('Dice-only and full evaluation differ')
            name = checkpoint_name(epoch, full)
            if enter or best:
                atomic_save(model.state_dict(), os.path.join(snapshot_path, name))
            if enter:
                board.append({'epoch': epoch, 'rank_dice': dice, 'file': name})
                board.sort(key=lambda x: (-x['rank_dice'], x['epoch']))
                # 保留历史曾经入榜的权重，榜单仅包含当前前 N；不自动删除正式实验结果。
                board = board[:args.synapse_topk_size]
                logging.info('Top-N accepted: %s; board=%s',name,board)
                with open(os.path.join(snapshot_path, 'topn.json'), 'w') as handle:
                    json.dump(board, handle, indent=2)
            if best:
                best_performance = dice
                atomic_save(model.state_dict(), os.path.join(snapshot_path, 'best.pth'))
            if last:
                atomic_save(model.state_dict(), os.path.join(snapshot_path, 'last_' + name))
        with open(os.path.join(snapshot_path, 'history.csv'), 'a') as handle:
            if epoch == 1:
                handle.write('epoch,loss,test_dice,seconds\n')
            handle.write(f'{epoch},{loss_sum/batches},{dice},{time.monotonic()-epoch_start}\n')
    writer.close()
    return "Training Finished!"
