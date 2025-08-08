import h5py
import numpy as np
import matplotlib.pyplot as plt
import glob
import pandas as pd
from PIL import Image
import os
import shutil

def save_images(h5_files, key='reconstruction', save_folder=None):
    
    for fname in h5_files:
        with h5py.File(fname, 'r') as f:
            if key in f:
                imgs = f[key]
                for i, img in enumerate(imgs):
                    
                    if img.max() <= 1.0:
                        img = img - img.min()
                        if img.max() > 0: img = img / img.max()
                        img = (img * 255).astype(np.uint8)
                    else: img = img.astype(np.uint8)

                    subfolder = os.path.join(save_folder, os.path.splitext(os.path.basename(fname))[0])
                    subfolder = os.path.basename(subfolder)
                    subfolder = os.path.join(save_dir, subfolder)
                    os.makedirs(subfolder, exist_ok=True)
                    img_pil = Image.fromarray(img)
                    img_pil.save(os.path.join(subfolder, f'slice_{i}.png'))


def copy_data(src_folder, dst_folder):
    
    # Create the destination folder if it doesn't exist
    os.makedirs(dst_folder, exist_ok=True)

    # Move each file
    acc4_cnt = 0
    acc8_cnt = 0
    for filename in os.listdir(src_folder):
        """
        if "acc4" in filename:
            acc4_cnt += 1
            if (acc4_cnt > 10): continue
        if "acc8" in filename:
            acc8_cnt += 1
            if (acc8_cnt > 10): continue
        """
                
        src_path = os.path.join(src_folder, filename)
        dst_path = os.path.join(dst_folder, filename)
        if os.path.isfile(src_path):
            shutil.copy(src_path, dst_path)
            
if __name__ == '__main__':

    result_files = glob.glob('/root/result/fi_Varnet/reconstructions_leaderboard/acc8/*.h5')
    save_dir = "/root/FastMRI_challenge/result_images"
    save_images(result_files, save_folder = save_dir)

    