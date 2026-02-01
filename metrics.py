"""
Các metrics để đánh giá model: Dice Score và IoU (Intersection over Union)
"""
import torch
import numpy as np


def dice_score(pred, target, threshold=0.5, smooth=1e-6):
    """
    Tính Dice Score (F1-score cho binary segmentation)
    
    Dice = 2 * |X ∩ Y| / (|X| + |Y|)
    
    Args:
        pred: Predicted probability, shape (B, 1, D, H, W) hoặc (B, D, H, W)
        target: Ground truth mask, shape (B, 1, D, H, W) hoặc (B, D, H, W)
        threshold: Ngưỡng để binarize prediction
        smooth: Smoothing factor
    
    Returns:
        Dice score (float)
    """
    # Squeeze nếu cần
    if pred.dim() == 5 and pred.size(1) == 1:
        pred = pred.squeeze(1)
    if target.dim() == 5 and target.size(1) == 1:
        target = target.squeeze(1)
    
    # Binarize prediction
    pred = (pred > threshold).float()
    
    # Flatten
    pred_flat = pred.view(pred.size(0), -1)
    target_flat = target.view(target.size(0), -1)
    
    # Tính intersection và union
    intersection = (pred_flat * target_flat).sum(dim=1)
    dice = (2. * intersection + smooth) / (pred_flat.sum(dim=1) + target_flat.sum(dim=1) + smooth)
    
    return dice.mean().item()


def iou_score(pred, target, threshold=0.5, smooth=1e-6):
    """
    Tính IoU (Intersection over Union) / Jaccard Index
    
    IoU = |X ∩ Y| / |X ∪ Y|
    
    Args:
        pred: Predicted probability, shape (B, 1, D, H, W) hoặc (B, D, H, W)
        target: Ground truth mask, shape (B, 1, D, H, W) hoặc (B, D, H, W)
        threshold: Ngưỡng để binarize prediction
        smooth: Smoothing factor
    
    Returns:
        IoU score (float)
    """
    # Squeeze nếu cần
    if pred.dim() == 5 and pred.size(1) == 1:
        pred = pred.squeeze(1)
    if target.dim() == 5 and target.size(1) == 1:
        target = target.squeeze(1)
    
    # Binarize prediction
    pred = (pred > threshold).float()
    
    # Flatten
    pred_flat = pred.view(pred.size(0), -1)
    target_flat = target.view(target.size(0), -1)
    
    # Tính intersection và union
    intersection = (pred_flat * target_flat).sum(dim=1)
    union = pred_flat.sum(dim=1) + target_flat.sum(dim=1) - intersection
    
    iou = (intersection + smooth) / (union + smooth)
    
    return iou.mean().item()


def precision_score(pred, target, threshold=0.5, smooth=1e-6):
    """
    Tính Precision
    
    Precision = TP / (TP + FP)
    
    Args:
        pred: Predicted probability
        target: Ground truth mask
        threshold: Ngưỡng để binarize prediction
        smooth: Smoothing factor
    
    Returns:
        Precision score (float)
    """
    if pred.dim() == 5 and pred.size(1) == 1:
        pred = pred.squeeze(1)
    if target.dim() == 5 and target.size(1) == 1:
        target = target.squeeze(1)
    
    pred = (pred > threshold).float()
    
    pred_flat = pred.view(pred.size(0), -1)
    target_flat = target.view(target.size(0), -1)
    
    tp = (pred_flat * target_flat).sum(dim=1)
    fp = (pred_flat * (1 - target_flat)).sum(dim=1)
    
    precision = (tp + smooth) / (tp + fp + smooth)
    
    return precision.mean().item()


def recall_score(pred, target, threshold=0.5, smooth=1e-6):
    """
    Tính Recall (Sensitivity)
    
    Recall = TP / (TP + FN)
    
    Args:
        pred: Predicted probability
        target: Ground truth mask
        threshold: Ngưỡng để binarize prediction
        smooth: Smoothing factor
    
    Returns:
        Recall score (float)
    """
    if pred.dim() == 5 and pred.size(1) == 1:
        pred = pred.squeeze(1)
    if target.dim() == 5 and target.size(1) == 1:
        target = target.squeeze(1)
    
    pred = (pred > threshold).float()
    
    pred_flat = pred.view(pred.size(0), -1)
    target_flat = target.view(target.size(0), -1)
    
    tp = (pred_flat * target_flat).sum(dim=1)
    fn = ((1 - pred_flat) * target_flat).sum(dim=1)
    
    recall = (tp + smooth) / (tp + fn + smooth)
    
    return recall.mean().item()


class MetricsCalculator:
    """Class để tính toán các metrics"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset tất cả metrics"""
        self.dice_scores = []
        self.iou_scores = []
        self.precision_scores = []
        self.recall_scores = []
    
    def update(self, pred, target):
        """
        Cập nhật metrics với batch mới
        
        Args:
            pred: Predicted probability (sau sigmoid)
            target: Ground truth mask
        """
        dice = dice_score(pred, target)
        iou = iou_score(pred, target)
        precision = precision_score(pred, target)
        recall = recall_score(pred, target)
        
        self.dice_scores.append(dice)
        self.iou_scores.append(iou)
        self.precision_scores.append(precision)
        self.recall_scores.append(recall)
    
    def get_metrics(self):
        """Lấy trung bình của tất cả metrics"""
        return {
            'dice': np.mean(self.dice_scores) if self.dice_scores else 0.0,
            'iou': np.mean(self.iou_scores) if self.iou_scores else 0.0,
            'precision': np.mean(self.precision_scores) if self.precision_scores else 0.0,
            'recall': np.mean(self.recall_scores) if self.recall_scores else 0.0
        }
    
    def print_metrics(self, prefix=""):
        """In ra các metrics"""
        metrics = self.get_metrics()
        print(f"{prefix}Dice: {metrics['dice']:.4f} | "
              f"IoU: {metrics['iou']:.4f} | "
              f"Precision: {metrics['precision']:.4f} | "
              f"Recall: {metrics['recall']:.4f}")
        return metrics


if __name__ == "__main__":
    # Test metrics
    batch_size = 2
    pred = torch.sigmoid(torch.randn(batch_size, 1, 64, 64, 64))
    target = torch.randint(0, 2, (batch_size, 1, 64, 64, 64)).float()
    
    print("Testing metrics...")
    print(f"Dice Score: {dice_score(pred, target):.4f}")
    print(f"IoU Score: {iou_score(pred, target):.4f}")
    print(f"Precision: {precision_score(pred, target):.4f}")
    print(f"Recall: {recall_score(pred, target):.4f}")
    
    # Test MetricsCalculator
    print("\nTesting MetricsCalculator...")
    calculator = MetricsCalculator()
    calculator.update(pred, target)
    calculator.update(pred, target)
    calculator.print_metrics(prefix="Average ")
