import shutil
import numpy as np
import torch
import torch.nn as nn
import time
from pathlib import Path
import copy
import GPUtil

from collections import defaultdict
from utils.data.load_data import create_data_loaders
from utils.data.transforms_mr import center_crop_to_smallest
from utils.common.utils import save_reconstructions, ssim_loss
from utils.common.loss_function import SSIMLoss
from utils.model.varnet import VarNet
from utils.model.feature_varnet_module import FIVarNetModule
from feature_varnet import FIVarNet, FeatureVarNet_sh_w
from PIL import Image
from torch.cuda.amp import autocast, GradScaler
import cv2
import gc

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:32"
accumulation_steps = 4

epoch_holder = {'epoch': 0}
def current_epoch_fn():
    return epoch_holder['epoch']

def generate_ssim_mask(image: torch.Tensor, part: str) -> np.ndarray:
    """
    Args:
        image: torch.Tensor of shape [H, W] (CPU)
        part: "brain" or "knee"
    Returns:
        mask: numpy.ndarray of shape [H, W], dtype float32
    """
    img_np = image.numpy()
    mask = np.zeros_like(img_np)

    threshold = 5e-5 if part == "brain" else 2e-5
    mask[img_np > threshold] = 1

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.erode(mask, kernel, iterations=1)
    mask = cv2.dilate(mask, kernel, iterations=15)
    mask = cv2.erode(mask, kernel, iterations=14)

    return mask.astype(np.float32)  # ensure float32



def train_epoch(args, epoch, model, data_loader, optimizer, lr_scheduler, loss_type, sub_loss_type, scaler):
    model.train()
    start_epoch = start_iter = time.perf_counter()
    len_loader = len(data_loader)
    total_loss = 0.
    count = 0
    optimizer.zero_grad()
    for iter, data in enumerate(data_loader):
        #if (iter > 40): break  # Short Version !!
            
        mask, kspace, target, maximum, data_path, _ = data
        img = target.cpu().numpy()
        img  = np.transpose(img , (1, 2, 0))
        
        if img.max() <= 1.0:
            img = img - img.min()
            if img.max() > 0: img = img / img.max()
            img = (img * 255).astype(np.uint8)
        else: img = img.astype(np.uint8)
            
        img  = np.squeeze(img)
        dir_path = os.path.join('aug_example', f'epoch_{epoch}')
        os.makedirs(dir_path,  exist_ok=True)
        if iter%100 == 0: Image.fromarray(img).save(os.path.join(dir_path, f'target_{iter}.png'))
            
        mask = mask.cuda(non_blocking=True)
        kspace = kspace.cuda(non_blocking=True)
        target = target.cuda(non_blocking=True)
        maximum = maximum.cuda(non_blocking=True)

        # Added by JH: Estimating acceleration
        acc_estimation = mask.shape[-2] / mask.sum() 
        #print(data_path, acc_estimation)
        #if (acc_estimation > 4): print(mask)
        if 3 < acc_estimation < 4: weight = 0.8
        elif 5 < acc_estimation < 6: weight = 1.2
        else: weight = 1.0

        
        with autocast():
            output = model(kspace, mask)
            target_c, output_c = center_crop_to_smallest(target, output) # crop to smallest
            #print(target_c.max(), target_c.min(), output_c.max(), output_c.min())
            #print(data_path[0].split("_")[0])
        
        masks = []
        for i in range(target_c.shape[0]):
            part = data_path[i].split("_")[0]
            mask_img = generate_ssim_mask(target_c[i].cpu(), part)  
            mask_img = torch.from_numpy(mask_img).float()
            masks.append(mask_img)
        mask_image = torch.stack(masks, dim=0).to(target_c.device)
              
        loss = weight * loss_type(output_c * mask_image, target_c * mask_image, maximum) # Weight Added, sub set to 0      
        #optimizer.zero_grad()
        loss.backward()
        
        # Gradient accumulation added
        if (iter + 1) % accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()

        #optimizer.step()
        total_loss += loss.item()

        """
        # mixed precision
        with autocast():
            output = model(kspace, mask)
            target_c, output_c = center_crop_to_smallest(target, output)
            #print(target_c.max(), target_c.min(), output_c.max(), output_c.min())
            loss = weight * (
                loss_type(output_c, target_c, maximum)
                #+ 0.0 * sub_loss_type(output_c, target_c) / maximum
            )
            #print(loss)
        
        # backward + accumulation
        scaler.scale(loss).backward()
        count += 1
        total_loss += loss.item()

        # 매 accumulation_steps마다 step & zero_grad
        if count % accumulation_steps == 0:
            scaler.step(optimizer)
            scaler.update()
            lr_scheduler.step()
            optimizer.zero_grad()
        """
        if iter % args.report_interval == 0:
            print(
                f'Epoch = [{epoch:3d}/{args.num_epochs:3d}] '
                f'Iter = [{iter:4d}/{len(data_loader):4d}] '
                f'Loss = {loss.item():.4g} '
                f'Time = {time.perf_counter() - start_iter:.4f}s',
            )
            start_iter = time.perf_counter()
            
        #del output, target_c, output_c, mask_image, masks, loss
        torch.cuda.empty_cache()
        gc.collect()
    
    if (iter + 1) % accumulation_steps != 0:
        optimizer.step()
        optimizer.zero_grad()
        
        
    total_loss = total_loss / len_loader

    return total_loss, time.perf_counter() - start_epoch


def validate(args, model, data_loader):
    model.eval()
    reconstructions = defaultdict(dict)
    targets = defaultdict(dict)
    start = time.perf_counter()

    # added 
    with torch.no_grad(), autocast():
        for iter, data in enumerate(data_loader):
            #if (iter > 40): break  # Short Version !!
            mask, kspace, target, maximum, fnames, slices = data
            kspace = kspace.cuda(non_blocking=True)
            mask = mask.cuda(non_blocking=True)
            output = model(kspace, mask)
            """
            for i in range(output.shape[0]):
                reconstructions[fnames[i]][int(slices[i])] = output[i].cpu().numpy()
                targets[fnames[i]][int(slices[i])] = target[i].numpy()
                """
            # for multiple batches
            for i in range(output.shape[0]):
                fname = fnames[i]
                slice_num = int(slices[i])
                recon = output[i].detach().cpu()
                tgt = target[i].detach().cpu()
                part = fname.split("_")[0]
    
                mask_np = generate_ssim_mask(tgt, part)
                mask_img = torch.from_numpy(mask_np).float()
                
                reconstructions[fname][slice_num] = (recon * mask_img).numpy()
                targets[fname][slice_num] = (tgt * mask_img).numpy()
                del recon, tgt, mask_img, mask_np
            gc.collect()

    for fname in reconstructions:
        reconstructions[fname] = np.stack(
            [out for _, out in sorted(reconstructions[fname].items())]
        )
    for fname in targets:
        targets[fname] = np.stack(
            [out for _, out in sorted(targets[fname].items())]
        )
    metric_loss = sum([ssim_loss(targets[fname], reconstructions[fname]) for fname in reconstructions])
    num_subjects = len(reconstructions)
    return metric_loss, num_subjects, reconstructions, targets, None, time.perf_counter() - start


def save_model(args, exp_dir, epoch, model, optimizer, best_val_loss, is_new_best):
    torch.save(
        {
            'epoch': epoch,
            'args': args,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'best_val_loss': best_val_loss,
            'exp_dir': exp_dir
        },
        f=exp_dir / 'model.pt'
    )
    if is_new_best:
        shutil.copyfile(exp_dir / 'model.pt', exp_dir / 'best_model.pt')

        
def train(args):
    device = torch.device(f'cuda:{args.GPU_NUM}' if torch.cuda.is_available() else 'cpu')
    torch.cuda.set_device(device)
    print('Current cuda device: ', torch.cuda.current_device())

    print(f"BUILDING FI VARNET, chans={args.chans}")

    scaler = GradScaler()
    """
    fivarnet = FIVarNet(
            num_cascades=8, #12
            pools=4,
            chans=32,
            sens_pools=4,
            sens_chans=8,
            acceleration=6,
        )

    model = FIVarNetModule(
        fi_varnet=fivarnet,
    )
    """
    feature_varnet = FeatureVarNet_sh_w(
            num_cascades=8,
            sens_chans=8,
            sens_pools=4,
            chans=32,
            pools=4,
        )
    
    model = FIVarNetModule(
        fi_varnet=feature_varnet,
        #lr=0.0003,
        #weight_decay=0.0,
        #max_steps = 65450, # 1235 steps per 1 epoch
        #ramp_steps = 600,
        #cosine_decay_start = 32725,
    )
    
    
    #model = VarNet(num_cascades=args.cascade, 
    #           chans=args.chans, 
    #           sens_chans=args.sens_chans)

    model.to(device=device)
    
    loss_type = SSIMLoss().to(device=device)
    sub_loss_type = nn.L1Loss().to(device=device)
    
    optimizers, lr_schedulers = model.configure_optimizers()
    optimizer   = optimizers[0]
    lr_scheduler= lr_schedulers[0]["scheduler"]
    
    optimizer = torch.optim.Adam(model.parameters(), args.lr)

    
    best_val_loss = 1.
    start_epoch = 0
    train_loader = create_data_loaders(data_path = args.data_path_train, args = args, mode = 0, shuffle = True, current_epoch_fn=current_epoch_fn)
    val_loader = create_data_loaders(data_path = args.data_path_val, args = args, mode = 1)
    val_loss_log = np.empty((0, 2))
    for epoch in range(start_epoch, args.num_epochs):
        print(f'Epoch #{epoch:2d} ............... {args.net_name} ...............')
        epoch_holder['epoch'] = epoch

        # empty cache
        torch.cuda.empty_cache()
        
        train_loss, train_time = train_epoch(args, epoch, model, train_loader, optimizer, lr_scheduler, loss_type, sub_loss_type, scaler)
        val_loss, num_subjects, reconstructions, targets, inputs, val_time = validate(args, model, val_loader)
        val_loss_log = np.append(val_loss_log, np.array([[epoch, val_loss]]), axis=0)
        file_path = os.path.join(args.val_loss_dir, "val_loss_log")
        np.save(file_path, val_loss_log)
        print(f"loss file saved! {file_path}")

        train_loss = torch.tensor(train_loss).cuda(non_blocking=True)
        val_loss = torch.tensor(val_loss).cuda(non_blocking=True)
        num_subjects = torch.tensor(num_subjects).cuda(non_blocking=True)

        val_loss = val_loss / num_subjects

        is_new_best = val_loss < best_val_loss
        best_val_loss = min(best_val_loss, val_loss)

        save_model(args, args.exp_dir, epoch + 1, model, optimizer, best_val_loss, is_new_best)
        print(
            f'Epoch = [{epoch:4d}/{args.num_epochs:4d}] TrainLoss = {train_loss:.4g} '
            f'ValLoss = {val_loss:.4g} TrainTime = {train_time:.4f}s ValTime = {val_time:.4f}s',
        )

        if is_new_best:
            print("@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@NewRecord@@@@@@@@@@@@@@@@@@@@@@@@@@@@")
            start = time.perf_counter()
            save_reconstructions(reconstructions, args.val_dir, targets=targets, inputs=inputs)
            print(
                f'ForwardTime = {time.perf_counter() - start:.4f}s',
            )
