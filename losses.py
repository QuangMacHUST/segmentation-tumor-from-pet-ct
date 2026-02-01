"""
Các hàm loss cho segmentation: Dice Loss, BCE Loss, TopK Loss
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Dice Loss cho binary segmentation
    Dice coefficient = 2 * |X ∩ Y| / (|X| + |Y|)
    Dice loss = 1 - Dice coefficient
    """
    
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        """
        Args:
            pred: Predicted logits, shape (B, 1, D, H, W)
            target: Ground truth mask, shape (B, 1, D, H, W)
        """
        # Apply sigmoid để có probability
        pred = torch.sigmoid(pred)
        
        # Flatten
        pred = pred.view(pred.size(0), -1)
        target = target.view(target.size(0), -1)
        
        # Tính intersection và union
        intersection = (pred * target).sum(dim=1)
        dice = (2. * intersection + self.smooth) / (pred.sum(dim=1) + target.sum(dim=1) + self.smooth)
        
        # Trả về loss (1 - dice)
        return 1 - dice.mean()


class BCELoss(nn.Module):
    """
    Binary Cross Entropy Loss với logits
    """
    
    def __init__(self):
        super(BCELoss, self).__init__()
        self.bce = nn.BCEWithLogitsLoss(reduction='mean')
    
    def forward(self, pred, target):
        """
        Args:
            pred: Predicted logits, shape (B, 1, D, H, W)
            target: Ground truth mask, shape (B, 1, D, H, W)
        """
        return self.bce(pred, target)


class TopKLoss(nn.Module):
    """
    TopK Loss - Chỉ tính loss trên k% pixels có loss cao nhất
    Giúp model focus vào các vùng khó phân đoạn
    """
    
    def __init__(self, k=0.5):
        """
        Args:
            k: Tỷ lệ pixels để tính loss (0 < k <= 1)
        """
        super(TopKLoss, self).__init__()
        self.k = k
        assert 0 < k <= 1, "k phải nằm trong khoảng (0, 1]"
    
    def forward(self, pred, target):
        """
        Args:
            pred: Predicted logits, shape (B, 1, D, H, W)
            target: Ground truth mask, shape (B, 1, D, H, W)
        """
        # Tính BCE loss cho từng pixel
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        
        # Flatten
        bce = bce.view(bce.size(0), -1)
        
        # Tính số lượng pixels cần lấy
        k_pixels = max(1, int(bce.size(1) * self.k))
        
        # Lấy top k pixels có loss cao nhất
        topk_loss, _ = torch.topk(bce, k_pixels, dim=1, sorted=False)
        
        # Trả về mean của top k loss
        return topk_loss.mean()


class CombinedLoss(nn.Module):
    """
    Combined Loss = alpha * Dice + beta * BCE + gamma * TopK
    """
    
    def __init__(self, dice_weight=0.5, bce_weight=0.3, topk_weight=0.2, 
                 topk_ratio=0.5, smooth=1.0):
        """
        Args:
            dice_weight: Trọng số cho Dice loss
            bce_weight: Trọng số cho BCE loss
            topk_weight: Trọng số cho TopK loss
            topk_ratio: Tỷ lệ pixels cho TopK loss
            smooth: Smoothing factor cho Dice loss
        """
        super(CombinedLoss, self).__init__()
        
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.topk_weight = topk_weight
        
        # Normalize weights
        total_weight = dice_weight + bce_weight + topk_weight
        self.dice_weight /= total_weight
        self.bce_weight /= total_weight
        self.topk_weight /= total_weight
        
        self.dice_loss = DiceLoss(smooth=smooth)
        self.bce_loss = BCELoss()
        self.topk_loss = TopKLoss(k=topk_ratio)
        
        print(f"\nCombined Loss weights:")
        print(f"  - Dice: {self.dice_weight:.3f}")
        print(f"  - BCE: {self.bce_weight:.3f}")
        print(f"  - TopK (ratio={topk_ratio}): {self.topk_weight:.3f}")
    
    def forward(self, pred, target):
        """
        Args:
            pred: Predicted logits, shape (B, 1, D, H, W)
            target: Ground truth mask, shape (B, 1, D, H, W)
        """
        dice = self.dice_loss(pred, target)
        bce = self.bce_loss(pred, target)
        topk = self.topk_loss(pred, target)
        
        total_loss = (self.dice_weight * dice + 
                     self.bce_weight * bce + 
                     self.topk_weight * topk)
        
        # Trả về tổng loss và các component losses
        return {
            'total': total_loss,
            'dice': dice.item(),
            'bce': bce.item(),
            'topk': topk.item()
        }


def get_loss_function(config):
    """Tạo loss function từ config"""
    loss_fn = CombinedLoss(
        dice_weight=config.DICE_WEIGHT,
        bce_weight=config.BCE_WEIGHT,
        topk_weight=config.TOPK_WEIGHT,
        topk_ratio=config.TOPK_RATIO
    )
    return loss_fn


if __name__ == "__main__":
    # Test các loss functions
    batch_size = 2
    pred = torch.randn(batch_size, 1, 64, 64, 64)
    target = torch.randint(0, 2, (batch_size, 1, 64, 64, 64)).float()
    
    print("Testing loss functions...")
    
    dice_loss = DiceLoss()
    print(f"Dice Loss: {dice_loss(pred, target):.4f}")
    
    bce_loss = BCELoss()
    print(f"BCE Loss: {bce_loss(pred, target):.4f}")
    
    topk_loss = TopKLoss(k=0.5)
    print(f"TopK Loss: {topk_loss(pred, target):.4f}")
    
    combined_loss = CombinedLoss(dice_weight=0.5, bce_weight=0.3, topk_weight=0.2)
    result = combined_loss(pred, target)
    print(f"\nCombined Loss:")
    print(f"  Total: {result['total']:.4f}")
    print(f"  Dice: {result['dice']:.4f}")
    print(f"  BCE: {result['bce']:.4f}")
    print(f"  TopK: {result['topk']:.4f}")
