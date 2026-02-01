"""
Script để visualize dữ liệu đầu vào sau preprocessing
Giúp hiểu rõ hơn về dữ liệu và quá trình tiền xử lý
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import torch
from config import Config
from dataset import create_data_loaders


def visualize_sample(sample, save_path=None):
    """
    Visualize một sample từ dataset
    
    Args:
        sample: Dictionary chứa 'image', 'mask', 'patient_id'
        save_path: Đường dẫn lưu hình (nếu None sẽ hiển thị)
    """
    image = sample['image'].numpy()  # (2, D, H, W)
    mask = sample['mask'].numpy()    # (1, D, H, W)
    patient_id = sample['patient_id']
    
    # Chọn 3 slices: đầu, giữa, cuối (theo chiều D)
    d = image.shape[1]
    slices = [d // 4, d // 2, 3 * d // 4]
    
    # Tạo figure
    fig, axes = plt.subplots(len(slices), 4, figsize=(16, 4*len(slices)))
    
    for idx, slice_idx in enumerate(slices):
        ct_slice = image[0, slice_idx, :, :]
        pet_slice = image[1, slice_idx, :, :]
        mask_slice = mask[0, slice_idx, :, :]
        
        # CT image
        axes[idx, 0].imshow(ct_slice, cmap='gray')
        axes[idx, 0].set_title(f'CT - Slice {slice_idx}', fontsize=12, fontweight='bold')
        axes[idx, 0].axis('off')
        
        # PET image
        axes[idx, 1].imshow(pet_slice, cmap='hot')
        axes[idx, 1].set_title(f'PET - Slice {slice_idx}', fontsize=12, fontweight='bold')
        axes[idx, 1].axis('off')
        
        # Mask
        axes[idx, 2].imshow(mask_slice, cmap='jet', vmin=0, vmax=1)
        axes[idx, 2].set_title(f'Mask - Slice {slice_idx}', fontsize=12, fontweight='bold')
        axes[idx, 2].axis('off')
        
        # CT + PET + Mask overlay
        # Tạo RGB image từ CT
        ct_rgb = np.stack([ct_slice, ct_slice, ct_slice], axis=-1)
        ct_rgb = (ct_rgb - ct_rgb.min()) / (ct_rgb.max() - ct_rgb.min() + 1e-6)
        
        # Overlay PET (màu đỏ)
        pet_norm = (pet_slice - pet_slice.min()) / (pet_slice.max() - pet_slice.min() + 1e-6)
        ct_rgb[:, :, 0] = np.maximum(ct_rgb[:, :, 0], pet_norm * 0.7)
        
        # Overlay mask (màu xanh lá)
        ct_rgb[:, :, 1] = np.maximum(ct_rgb[:, :, 1], mask_slice * 0.8)
        
        axes[idx, 3].imshow(ct_rgb)
        axes[idx, 3].set_title(f'Overlay - Slice {slice_idx}', fontsize=12, fontweight='bold')
        axes[idx, 3].axis('off')
    
    fig.suptitle(f'Bệnh nhân: {patient_id}\n'
                f'Shape: CT={image[0].shape}, PET={image[1].shape}, Mask={mask[0].shape}',
                fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Đã lưu: {save_path}")
        plt.close()
    else:
        plt.show()


def visualize_preprocessing_stats(loader, num_samples=10):
    """
    Tính toán và visualize các thống kê về preprocessing
    
    Args:
        loader: DataLoader
        num_samples: Số samples để tính thống kê
    """
    ct_values = []
    pet_values = []
    mask_ratios = []
    
    print(f"Đang thu thập thống kê từ {num_samples} samples...")
    
    for i, batch in enumerate(loader):
        if i >= num_samples:
            break
        
        image = batch['image'][0].numpy()  # Lấy sample đầu tiên
        mask = batch['mask'][0].numpy()
        
        ct = image[0].flatten()
        pet = image[1].flatten()
        
        ct_values.extend(ct.tolist())
        pet_values.extend(pet.tolist())
        
        # Tỉ lệ tumor trong mask
        mask_ratio = np.sum(mask > 0) / mask.size
        mask_ratios.append(mask_ratio)
    
    ct_values = np.array(ct_values)
    pet_values = np.array(pet_values)
    mask_ratios = np.array(mask_ratios)
    
    # Visualize
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # CT histogram
    axes[0, 0].hist(ct_values, bins=100, color='blue', alpha=0.7)
    axes[0, 0].set_xlabel('CT Values (normalized)', fontsize=12)
    axes[0, 0].set_ylabel('Frequency', fontsize=12)
    axes[0, 0].set_title(f'Phân phối giá trị CT\nMean={ct_values.mean():.3f}, Std={ct_values.std():.3f}',
                        fontsize=12, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    
    # PET histogram
    axes[0, 1].hist(pet_values, bins=100, color='red', alpha=0.7)
    axes[0, 1].set_xlabel('PET Values (normalized)', fontsize=12)
    axes[0, 1].set_ylabel('Frequency', fontsize=12)
    axes[0, 1].set_title(f'Phân phối giá trị PET\nMean={pet_values.mean():.3f}, Std={pet_values.std():.3f}',
                        fontsize=12, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Mask ratio
    axes[1, 0].hist(mask_ratios * 100, bins=20, color='green', alpha=0.7)
    axes[1, 0].set_xlabel('Tumor Ratio (%)', fontsize=12)
    axes[1, 0].set_ylabel('Number of Samples', fontsize=12)
    axes[1, 0].set_title(f'Tỉ lệ vùng tumor trong mask\nMean={mask_ratios.mean()*100:.2f}%',
                        fontsize=12, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Box plot
    box_data = [ct_values, pet_values]
    axes[1, 1].boxplot(box_data, labels=['CT', 'PET'])
    axes[1, 1].set_ylabel('Normalized Values', fontsize=12)
    axes[1, 1].set_title('Box Plot so sánh CT và PET', fontsize=12, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    return fig


def main():
    """Main function để visualize dữ liệu"""
    print("="*80)
    print("VISUALIZE DỮ LIỆU SAU PREPROCESSING")
    print("="*80)
    
    config = Config()
    
    # Tạo thư mục lưu visualizations
    viz_dir = os.path.join(config.VISUALIZATIONS_DIR, 'data_preprocessing')
    os.makedirs(viz_dir, exist_ok=True)
    
    # Load data
    print("\nĐang load dữ liệu...")
    train_loader, val_loader = create_data_loaders(config)
    
    # Visualize một số samples từ training set
    print("\n" + "="*80)
    print("VISUALIZE TRAINING SAMPLES")
    print("="*80)
    
    num_samples = 5
    for i, batch in enumerate(train_loader):
        if i >= num_samples:
            break
        
        sample = {
            'image': batch['image'][0],  # Lấy sample đầu tiên trong batch
            'mask': batch['mask'][0],
            'patient_id': batch['patient_id'][0]
        }
        
        save_path = os.path.join(viz_dir, f'train_sample_{i+1}_{sample["patient_id"]}.png')
        print(f"\nVisualizing sample {i+1}/{num_samples}: {sample['patient_id']}")
        visualize_sample(sample, save_path)
    
    # Visualize một số samples từ validation set
    print("\n" + "="*80)
    print("VISUALIZE VALIDATION SAMPLES")
    print("="*80)
    
    num_samples = 3
    for i, batch in enumerate(val_loader):
        if i >= num_samples:
            break
        
        sample = {
            'image': batch['image'][0],
            'mask': batch['mask'][0],
            'patient_id': batch['patient_id'][0]
        }
        
        save_path = os.path.join(viz_dir, f'val_sample_{i+1}_{sample["patient_id"]}.png')
        print(f"\nVisualizing sample {i+1}/{num_samples}: {sample['patient_id']}")
        visualize_sample(sample, save_path)
    
    # Visualize preprocessing statistics
    print("\n" + "="*80)
    print("THỐNG KÊ PREPROCESSING")
    print("="*80)
    
    fig = visualize_preprocessing_stats(train_loader, num_samples=10)
    stats_path = os.path.join(viz_dir, 'preprocessing_stats.png')
    fig.savefig(stats_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nĐã lưu thống kê tại: {stats_path}")
    
    print("\n" + "="*80)
    print("HOÀN THÀNH!")
    print("="*80)
    print(f"\nTất cả visualizations đã được lưu tại: {viz_dir}")
    print("\nCác files đã tạo:")
    for file in os.listdir(viz_dir):
        print(f"  - {file}")


if __name__ == "__main__":
    main()
