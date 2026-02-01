"""
Script chính để training NN-UNet cho segmentation khối u từ ảnh PET-CT
"""
import os
import time
import torch
import torch.optim as optim
from tqdm import tqdm

from config import Config
from dataset import create_data_loaders
from model import get_model
from losses import get_loss_function
from metrics import MetricsCalculator, dice_score, iou_score
from utils import (
    create_directories, 
    save_checkpoint, 
    plot_losses, 
    plot_metrics,
    visualize_segmentation,
    save_training_log,
    set_seed
)


def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """
    Training cho 1 epoch
    
    Returns:
        Dictionary chứa average losses và metrics
    """
    model.train()
    
    # Tracking losses và metrics
    total_loss = 0.0
    dice_loss_sum = 0.0
    bce_loss_sum = 0.0
    topk_loss_sum = 0.0
    
    metrics_calc = MetricsCalculator()
    
    # Progress bar
    pbar = tqdm(train_loader, desc=f'Epoch {epoch} [Train]')
    
    for batch_idx, batch in enumerate(pbar):
        images = batch['image'].to(device)  # (B, 2, D, H, W)
        masks = batch['mask'].to(device)    # (B, 1, D, H, W)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        pred = outputs['output']  # (B, 1, D, H, W)
        
        # Tính loss
        loss_dict = criterion(pred, masks)
        loss = loss_dict['total']
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Tracking
        total_loss += loss.item()
        dice_loss_sum += loss_dict['dice']
        bce_loss_sum += loss_dict['bce']
        topk_loss_sum += loss_dict['topk']
        
        # Tính metrics (chuyển pred qua sigmoid trước)
        pred_prob = torch.sigmoid(pred)
        metrics_calc.update(pred_prob, masks)
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'dice_loss': f"{loss_dict['dice']:.4f}"
        })
    
    # Tính average
    num_batches = len(train_loader)
    avg_losses = {
        'total': total_loss / num_batches,
        'dice': dice_loss_sum / num_batches,
        'bce': bce_loss_sum / num_batches,
        'topk': topk_loss_sum / num_batches
    }
    
    avg_metrics = metrics_calc.get_metrics()
    
    return avg_losses, avg_metrics


def validate(model, val_loader, criterion, device, epoch, config, visualize=False):
    """
    Validation
    
    Returns:
        Dictionary chứa average losses và metrics
    """
    model.eval()
    
    # Tracking losses và metrics
    total_loss = 0.0
    dice_loss_sum = 0.0
    bce_loss_sum = 0.0
    topk_loss_sum = 0.0
    
    metrics_calc = MetricsCalculator()
    
    # Progress bar
    pbar = tqdm(val_loader, desc=f'Epoch {epoch} [Val]  ')
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            patient_ids = batch['patient_id']
            
            # Forward pass
            outputs = model(images)
            pred = outputs['output']
            
            # Tính loss
            loss_dict = criterion(pred, masks)
            loss = loss_dict['total']
            
            # Tracking
            total_loss += loss.item()
            dice_loss_sum += loss_dict['dice']
            bce_loss_sum += loss_dict['bce']
            topk_loss_sum += loss_dict['topk']
            
            # Tính metrics
            pred_prob = torch.sigmoid(pred)
            metrics_calc.update(pred_prob, masks)
            
            # Visualize một số samples
            if visualize and batch_idx < 3:  # Visualize 3 samples đầu tiên
                for i in range(images.size(0)):
                    visualize_segmentation(
                        images[i], 
                        masks[i], 
                        pred_prob[i],
                        patient_ids[i],
                        config,
                        epoch
                    )
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'dice_loss': f"{loss_dict['dice']:.4f}"
            })
    
    # Tính average
    num_batches = len(val_loader)
    avg_losses = {
        'total': total_loss / num_batches,
        'dice': dice_loss_sum / num_batches,
        'bce': bce_loss_sum / num_batches,
        'topk': topk_loss_sum / num_batches
    }
    
    avg_metrics = metrics_calc.get_metrics()
    
    return avg_losses, avg_metrics


def train(config):
    """
    Main training function
    """
    print("="*80)
    print("BẮT ĐẦU TRAINING NN-UNET CHO SEGMENTATION KHỐI U TỪ ẢNH PET-CT")
    print("="*80)
    
    # Set random seed
    set_seed(config.SEED)
    
    # Tạo thư mục
    create_directories(config)
    
    # Set device
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    
    # Tạo data loaders
    print("\n" + "="*80)
    print("CHUẨN BỊ DỮ LIỆU")
    print("="*80)
    train_loader, val_loader = create_data_loaders(config)
    
    # Tạo model
    print("\n" + "="*80)
    print("KHỞI TẠO MODEL")
    print("="*80)
    model = get_model(config).to(device)
    
    # Tạo loss function
    print("\n" + "="*80)
    print("KHỞI TẠO LOSS FUNCTION")
    print("="*80)
    criterion = get_loss_function(config)
    
    # Tạo optimizer
    optimizer = optim.Adam(
        model.parameters(), 
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='min', 
        factor=0.5, 
        patience=10,
        verbose=True
    )
    
    print(f"\nOptimizer: Adam")
    print(f"Learning rate: {config.LEARNING_RATE}")
    print(f"Weight decay: {config.WEIGHT_DECAY}")
    print(f"Scheduler: ReduceLROnPlateau (factor=0.5, patience=10)")
    
    # Tracking history
    train_losses_history = {'total': [], 'dice': [], 'bce': [], 'topk': []}
    val_losses_history = {'total': [], 'dice': [], 'bce': [], 'topk': []}
    train_metrics_history = {'dice': [], 'iou': [], 'precision': [], 'recall': []}
    val_metrics_history = {'dice': [], 'iou': [], 'precision': [], 'recall': []}
    
    best_val_dice = 0.0
    
    # Training loop
    print("\n" + "="*80)
    print("BẮT ĐẦU TRAINING")
    print("="*80)
    print(f"Tổng số epochs: {config.NUM_EPOCHS}")
    print(f"Batch size: {config.BATCH_SIZE}")
    print(f"Validation interval: {config.VAL_INTERVAL} epoch(s)")
    print(f"Save interval: {config.SAVE_INTERVAL} epoch(s)")
    print(f"Visualization interval: {config.VIS_INTERVAL} epoch(s)")
    print("="*80 + "\n")
    
    for epoch in range(1, config.NUM_EPOCHS + 1):
        epoch_start_time = time.time()
        
        print(f"\n{'='*80}")
        print(f"EPOCH {epoch}/{config.NUM_EPOCHS}")
        print(f"{'='*80}")
        
        # Training
        train_losses, train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        
        # Validation
        visualize = (epoch % config.VIS_INTERVAL == 0)
        val_losses, val_metrics = validate(
            model, val_loader, criterion, device, epoch, config, visualize
        )
        
        # Update learning rate
        scheduler.step(val_losses['total'])
        current_lr = optimizer.param_groups[0]['lr']
        
        # Lưu history
        for key in train_losses_history.keys():
            train_losses_history[key].append(train_losses[key])
            val_losses_history[key].append(val_losses[key])
        
        for key in train_metrics_history.keys():
            train_metrics_history[key].append(train_metrics[key])
            val_metrics_history[key].append(val_metrics[key])
        
        # Tính thời gian
        epoch_time = time.time() - epoch_start_time
        
        # In kết quả
        print(f"\n{'='*80}")
        print(f"KẾT QUẢ EPOCH {epoch}")
        print(f"{'='*80}")
        print(f"\nThời gian: {epoch_time:.2f}s")
        print(f"Learning rate: {current_lr:.2e}")
        
        print(f"\nTRAINING LOSSES:")
        print(f"  Total Loss: {train_losses['total']:.4f}")
        print(f"  Dice Loss:  {train_losses['dice']:.4f}")
        print(f"  BCE Loss:   {train_losses['bce']:.4f}")
        print(f"  TopK Loss:  {train_losses['topk']:.4f}")
        
        print(f"\nVALIDATION LOSSES:")
        print(f"  Total Loss: {val_losses['total']:.4f}")
        print(f"  Dice Loss:  {val_losses['dice']:.4f}")
        print(f"  BCE Loss:   {val_losses['bce']:.4f}")
        print(f"  TopK Loss:  {val_losses['topk']:.4f}")
        
        print(f"\nTRAINING METRICS:")
        print(f"  Dice:      {train_metrics['dice']:.4f}")
        print(f"  IoU:       {train_metrics['iou']:.4f}")
        print(f"  Precision: {train_metrics['precision']:.4f}")
        print(f"  Recall:    {train_metrics['recall']:.4f}")
        
        print(f"\nVALIDATION METRICS:")
        print(f"  Dice:      {val_metrics['dice']:.4f}")
        print(f"  IoU:       {val_metrics['iou']:.4f}")
        print(f"  Precision: {val_metrics['precision']:.4f}")
        print(f"  Recall:    {val_metrics['recall']:.4f}")
        
        # Kiểm tra best model
        if val_metrics['dice'] > best_val_dice:
            best_val_dice = val_metrics['dice']
            print(f"\n🎉 NEW BEST MODEL! Validation Dice: {best_val_dice:.4f}")
        
        # Lưu checkpoint
        if epoch % config.SAVE_INTERVAL == 0:
            save_checkpoint(
                model, optimizer, epoch, 
                val_losses['total'], val_metrics, 
                config
            )
        
        # Plot losses và metrics
        plot_losses(train_losses_history, val_losses_history, config, epoch)
        plot_metrics(train_metrics_history, val_metrics_history, config, epoch)
        
        # Lưu training log
        save_training_log(
            epoch, train_losses, val_losses,
            train_metrics, val_metrics,
            current_lr, epoch_time, config
        )
        
        print(f"{'='*80}\n")
    
    # Training hoàn thành
    print("\n" + "="*80)
    print("TRAINING HOÀN THÀNH!")
    print("="*80)
    print(f"\nBest Validation Dice Score: {best_val_dice:.4f}")
    print(f"Kết quả đã được lưu tại: {config.RESULTS_DIR}")
    print(f"  - Checkpoints: {config.CHECKPOINTS_DIR}")
    print(f"  - Logs: {config.LOGS_DIR}")
    print(f"  - Visualizations: {config.VISUALIZATIONS_DIR}")
    print("\n" + "="*80)


if __name__ == "__main__":
    config = Config()
    train(config)
