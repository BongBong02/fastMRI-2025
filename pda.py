import h5py
import numpy as np
import matplotlib.pyplot as plt
import glob
import pandas as pd

def load_gt_stats(h5_files, key='image_label'):
    images = []
    for fname in h5_files:
        if "brain" in fname: continue
        with h5py.File(fname, 'r') as f:
            if key in f:
                img = f[key][()]
                for i in range(img.shape[0]): images.append(img[i])
    if len(images) == 0: return None, None
    images = np.stack(images, axis=0)  # shape: (num_images, height, width)
    pixelwise_mean = np.mean(images, axis=0)
    pixelwise_var = np.var(images, axis=0)
    print("Done: ", str(len(images)))
    return pixelwise_mean.flatten(), pixelwise_var.flatten()

def count_knee_brain(files):
    knee_count = 0
    brain_count = 0
    for f in files:
        fname = f.lower()
        if 'knee' in fname:
            knee_count += 1
        elif 'brain' in fname:
            brain_count += 1
    return knee_count, brain_count

def average_slices(h5_files, key='image_label'):
    slice_counts = []
    for fname in h5_files:
        if "brain" in fname: continue
        try:
            with h5py.File(fname, 'r') as f:
                if key in f:
                    data = f[key][()]
                    # Number of slices is the first dimension
                    slice_counts.append(data.shape[0])
        except Exception as e:
            print(f"Error reading {fname}: {e}")
    if len(slice_counts) == 0:
        return 0
    return np.mean(slice_counts)

if __name__ == '__main__':

    train_files = glob.glob('/root/Data/train/image/*.h5')
    val_files = glob.glob('/root/Data/val/image/*.h5')
    test_files = glob.glob('/root/Data/leaderboard/acc4/image/*.h5')
    
    train_mean, train_var = load_gt_stats(train_files)
    val_mean, val_var = load_gt_stats(val_files)
    test_mean, test_var = load_gt_stats(test_files)
    
    print('Train: mean =', np.mean(train_mean), 'variance =', np.mean(train_var))
    print('Validation: mean =', np.mean(val_mean), 'variance =', np.mean(val_var))
    print('Test: mean =', np.mean(test_mean), 'variance =', np.mean(test_var))

    pd.DataFrame({'mean': train_mean}).to_csv('train_mean.csv', index=False, header=False)
    pd.DataFrame({'mean': val_mean}).to_csv('val_mean.csv', index=False, header=False)
    pd.DataFrame({'mean': test_mean}).to_csv('test_mean.csv', index=False, header=False)
    
    pd.DataFrame({'std': train_var}).to_csv('train_std.csv', index=False, header=False)
    pd.DataFrame({'std': val_var}).to_csv('val_std.csv', index=False, header=False)
    pd.DataFrame({'std': test_var}).to_csv('test_std.csv', index=False, header=False)


    train_avg_slices = average_slices(train_files)
    val_avg_slices = average_slices(val_files)
    test_avg_slices = average_slices(test_files)
    
    print("Train set average slices:", train_avg_slices)
    print("Validation set average slices:", val_avg_slices)
    print("Test set average slices:", test_avg_slices)
    print("--------------------------------------")
    print("As slice index increases, brain area is smaller and knee area is bigger")
    
    """
    train_knee, train_brain = count_knee_brain(train_files)
    val_knee, val_brain = count_knee_brain(val_files)
    test_knee, test_brain = count_knee_brain(test_files)

    print("Train set:   Knee =", train_knee, ", Brain =", train_brain)
    print("Val set:     Knee =", val_knee, ", Brain =", val_brain)
    print("Test set:    Knee =", test_knee, ", Brain =", test_brain)
    """
