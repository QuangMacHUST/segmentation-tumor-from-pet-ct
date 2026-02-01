"""
Các hàm tiện ích: visualization, checkpoint saving/loading, logging
"""
import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import matplotlib
matplotlib.use('Agg')  # Sử dụng backend không cần GUI


def create_directories(config):
    """Tạo các thư mục cần thiết"""
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    os.makedirs(config.CHECKPOINTS_DIR, exist_ok=True)
    os.makedirs(config.LOGS_DIR, exist_ok=True)
    os.makedirs(config.VISUALIZATIONS_DIR, exist_ok=True)
    
    # Tạo thư mục cho từng loại visualization
    os.makedirs(os.path.join(config.VISUALIZATIONS_DIR, 'loss_plots'), exist_ok=True)
    os.makedirs(os.path.join(config.VISUALIZATIONS_DIR, 'segmentations'), exist_ok=True)
    os.makedirs(os.path.join(config.VISUALIZATIONS_DIR, 'metrics_plots'), exist_ok=True)
    
    print(f"Đã tạo thư mục kết quả tại: {config.RESULTS_DIR}")


def save_checkpoint(model, optimizer, epoch, loss, metrics, config, filename=None):
    """
    Lưu checkpoint của model
    
    Args:
        model: Model cần lưu
        optimizer: Optimizer
        epoch: Epoch hiện tại
        loss: Loss hiện tại
        metrics: Dictionary chứa các metrics
        config: Config object
        filename: Tên file (nếu None sẽ dùng tên mặc định)
    """
    if filename is None:
        filename = f"checkpoint_epoch_{epoch:03d}.pth"
    
    checkpoint_path = os.path.join(config.CHECKPOINTS_DIR, filename)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'metrics': metrics,
        'config': {
            'in_channels': config.IN_CHANNELS,
            'out_channels': config.OUT_CHANNELS,
            'init_features': config.INIT_FEATURES,
            'learning_rate': config.LEARNING_RATE,
        }
    }
    
    torch.save(checkpoint, checkpoint_path)
    print(f"Đã lưu checkpoint: {checkpoint_path}")
    
    # Lưu best model riêng
    best_path = os.path.join(config.CHECKPOINTS_DIR, "best_model.pth")
    if not os.path.exists(best_path):
        torch.save(checkpoint, best_path)
    else:
        # Kiểm tra xem có phải best model không (dựa trên Dice score)
        best_checkpoint = torch.load(best_path)
        if metrics.get('dice', 0) > best_checkpoint['metrics'].get('dice', 0):
            torch.save(checkpoint, best_path)
            print(f"Đã cập nhật best model (Dice: {metrics['dice']:.4f})")


def load_checkpoint(model, optimizer, config, filename="best_model.pth"):
    """
    Load checkpoint
    
    Args:
        model: Model để load weights
        optimizer: Optimizer để load state
        config: Config object
        filename: Tên file checkpoint
    
    Returns:
        epoch, loss, metrics
    """
    checkpoint_path = os.path.join(config.CHECKPOINTS_DIR, filename)
    
    if not os.path.exists(checkpoint_path):
        print(f"Không tìm thấy checkpoint: {checkpoint_path}")
        return 0, float('inf'), {}
    
    checkpoint = torch.load(checkpoint_path, map_location=config.DEVICE)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    epoch = checkpoint['epoch']
    loss = checkpoint['loss']
    metrics = checkpoint['metrics']
    
    print(f"Đã load checkpoint từ epoch {epoch}")
    print(f"Loss: {loss:.4f}, Dice: {metrics.get('dice', 0):.4f}")
    
    return epoch, loss, metrics


def plot_losses(train_losses, val_losses, config, epoch):
    """
    Vẽ đồ thị loss theo epochs
    
    Args:
        train_losses: Dictionary chứa losses của training
        val_losses: Dictionary chứa losses của validation
        config: Config object
        epoch: Epoch hiện tại
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    epochs = range(1, len(train_losses['total']) + 1)
    
    # Total loss
    axes[0, 0].plot(epochs, train_losses['total'], 'b-', label='Train', linewidth=2)
    axes[0, 0].plot(epochs, val_losses['total'], 'r-', label='Validation', linewidth=2)
    axes[0, 0].set_xlabel('Epoch', fontsize=12)
    axes[0, 0].set_ylabel('Total Loss', fontsize=12)
    axes[0, 0].set_title('Tổng Loss', fontsize=14, fontweight='bold')
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)
    
    # Dice loss
    axes[0, 1].plot(epochs, train_losses['dice'], 'b-', label='Train', linewidth=2)
    axes[0, 1].plot(epochs, val_losses['dice'], 'r-', label='Validation', linewidth=2)
    axes[0, 1].set_xlabel('Epoch', fontsize=12)
    axes[0, 1].set_ylabel('Dice Loss', fontsize=12)
    axes[0, 1].set_title('Dice Loss', fontsize=14, fontweight='bold')
    axes[0, 1].legend(fontsize=10)
    axes[0, 1].grid(True, alpha=0.3)
    
    # BCE loss
    axes[1, 0].plot(epochs, train_losses['bce'], 'b-', label='Train', linewidth=2)
    axes[1, 0].plot(epochs, val_losses['bce'], 'r-', label='Validation', linewidth=2)
    axes[1, 0].set_xlabel('Epoch', fontsize=12)
    axes[1, 0].set_ylabel('BCE Loss', fontsize=12)
    axes[1, 0].set_title('BCE Loss', fontsize=14, fontweight='bold')
    axes[1, 0].legend(fontsize=10)
    axes[1, 0].grid(True, alpha=0.3)
    
    # TopK loss
    axes[1, 1].plot(epochs, train_losses['topk'], 'b-', label='Train', linewidth=2)
    axes[1, 1].plot(epochs, val_losses['topk'], 'r-', label='Validation', linewidth=2)
    axes[1, 1].set_xlabel('Epoch', fontsize=12)
    axes[1, 1].set_ylabel('TopK Loss', fontsize=12)
    axes[1, 1].set_title('TopK Loss', fontsize=14, fontweight='bold')
    axes[1, 1].legend(fontsize=10)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    save_path = os.path.join(config.VISUALIZATIONS_DIR, 'loss_plots', f'losses_epoch_{epoch:03d}.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Đã lưu đồ thị loss: {save_path}")


def plot_metrics(train_metrics, val_metrics, config, epoch):
    """
    Vẽ đồ thị metrics (Dice, IoU) theo epochs
    
    Args:
        train_metrics: Dictionary chứa metrics của training
        val_metrics: Dictionary chứa metrics của validation
        config: Config object
        epoch: Epoch hiện tại
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    epochs = range(1, len(train_metrics['dice']) + 1)
    
    # Dice score
    axes[0].plot(epochs, train_metrics['dice'], 'b-', label='Train', linewidth=2, marker='o')
    axes[0].plot(epochs, val_metrics['dice'], 'r-', label='Validation', linewidth=2, marker='s')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Dice Score', fontsize=12)
    axes[0].set_title('Dice Score theo Epochs', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim([0, 1])
    
    # IoU score
    axes[1].plot(epochs, train_metrics['iou'], 'b-', label='Train', linewidth=2, marker='o')
    axes[1].plot(epochs, val_metrics['iou'], 'r-', label='Validation', linewidth=2, marker='s')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('IoU Score', fontsize=12)
    axes[1].set_title('IoU Score theo Epochs', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([0, 1])
    
    plt.tight_layout()
    
    save_path = os.path.join(config.VISUALIZATIONS_DIR, 'metrics_plots', f'metrics_epoch_{epoch:03d}.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Đã lưu đồ thị metrics: {save_path}")


def visualize_segmentation(image, mask, pred, patient_id, config, epoch, slice_idx=None):
    """
    Visualize kết quả segmentation (hiển thị 1 slice 2D từ volume 3D)
    
    Args:
        image: Input image (2, D, H, W) - CT và PET
        mask: Ground truth mask (1, D, H, W)
        pred: Predicted mask (1, D, H, W)
        patient_id: ID bệnh nhân
        config: Config object
        epoch: Epoch hiện tại
        slice_idx: Index của slice cần hiển thị (nếu None sẽ chọn slice giữa)
    """
    # Chuyển về numpy và lấy 1 slice
    image = image.cpu().numpy()
    mask = mask.cpu().numpy()
    pred = pred.cpu().numpy()
    
    # Lấy slice giữa nếu không chỉ định
    if slice_idx is None:
        slice_idx = image.shape[1] // 2
    
    ct_slice = image[0, slice_idx, :, :]
    pet_slice = image[1, slice_idx, :, :]
    mask_slice = mask[0, slice_idx, :, :]
    pred_slice = (pred[0, slice_idx, :, :] > 0.5).astype(np.float32)
    
    # Tạo figure
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # CT image
    axes[0, 0].imshow(ct_slice, cmap='gray')
    axes[0, 0].set_title('CT Image', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    # PET image
    axes[0, 1].imshow(pet_slice, cmap='hot')
    axes[0, 1].set_title('PET Image', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    
    # Ground truth mask
    axes[0, 2].imshow(mask_slice, cmap='jet', vmin=0, vmax=1)
    axes[0, 2].set_title('Ground Truth', fontsize=12, fontweight='bold')
    axes[0, 2].axis('off')
    
    # CT with GT overlay
    axes[1, 0].imshow(ct_slice, cmap='gray')
    axes[1, 0].imshow(mask_slice, cmap='jet', alpha=0.5 * (mask_slice > 0))
    axes[1, 0].set_title('CT + Ground Truth', fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')
    
    # Predicted mask
    axes[1, 1].imshow(pred_slice, cmap='jet', vmin=0, vmax=1)
    axes[1, 1].set_title('Prediction', fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    
    # CT with prediction overlay
    axes[1, 2].imshow(ct_slice, cmap='gray')
    axes[1, 2].imshow(pred_slice, cmap='jet', alpha=0.5 * (pred_slice > 0))
    axes[1, 2].set_title('CT + Prediction', fontsize=12, fontweight='bold')
    axes[1, 2].axis('off')
    
    # Tính metrics cho slice này
    dice = 2 * np.sum(pred_slice * mask_slice) / (np.sum(pred_slice) + np.sum(mask_slice) + 1e-6)
    intersection = np.sum(pred_slice * mask_slice)
    union = np.sum(pred_slice) + np.sum(mask_slice) - intersection
    iou = intersection / (union + 1e-6)
    
    fig.suptitle(f'Epoch {epoch} - Patient {patient_id} - Slice {slice_idx}\n'
                f'Dice: {dice:.4f} | IoU: {iou:.4f}', 
                fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    save_dir = os.path.join(config.VISUALIZATIONS_DIR, 'segmentations', f'epoch_{epoch:03d}')
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f'{patient_id}_slice_{slice_idx}.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def save_training_log(epoch, train_loss, val_loss, train_metrics, val_metrics, 
                     learning_rate, epoch_time, config):
    """
    Lưu log training vào file JSON
    
    Args:
        epoch: Epoch hiện tại
        train_loss: Dictionary training losses
        val_loss: Dictionary validation losses
        train_metrics: Dictionary training metrics
        val_metrics: Dictionary validation metrics
        learning_rate: Learning rate hiện tại
        epoch_time: Thời gian training 1 epoch (giây)
        config: Config object
    """
    log_file = os.path.join(config.LOGS_DIR, 'training_log.json')
    
    log_entry = {
        'epoch': epoch,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'train_loss': train_loss,
        'val_loss': val_loss,
        'train_metrics': train_metrics,
        'val_metrics': val_metrics,
        'learning_rate': learning_rate,
        'epoch_time_seconds': epoch_time
    }
    
    # Load existing logs
    if os.path.exists(log_file):
        with open(log_file, 'r', encoding='utf-8') as f:
            logs = json.load(f)
    else:
        logs = []
    
    logs.append(log_entry)
    
    # Save logs
    with open(log_file, 'w', encoding='utf-8') as f:
        json.dump(logs, f, indent=2, ensure_ascii=False)


def set_seed(seed):
    """Set random seed cho reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    import random
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Random seed đã được set: {seed}")
