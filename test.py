"""
Script để test model đã training trên test set
"""
import os
import torch
from tqdm import tqdm

from config import Config
from dataset import create_test_loader
from model import get_model
from metrics import MetricsCalculator
from utils import visualize_segmentation, set_seed


def test(config, checkpoint_path=None):
    """
    Test model trên test set
    
    Args:
        config: Config object
        checkpoint_path: Đường dẫn tới checkpoint (nếu None sẽ dùng best_model.pth)
    """
    print("="*80)
    print("BẮT ĐẦU TEST MODEL TRÊN TEST SET")
    print("="*80)
    
    # Set random seed
    set_seed(config.SEED)
    
    # Set device
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    
    # Load test data
    print("\n" + "="*80)
    print("CHUẨN BỊ DỮ LIỆU TEST")
    print("="*80)
    test_loader = create_test_loader(config)
    
    # Tạo model
    print("\n" + "="*80)
    print("LOAD MODEL")
    print("="*80)
    model = get_model(config).to(device)
    
    # Load checkpoint
    if checkpoint_path is None:
        checkpoint_path = os.path.join(config.CHECKPOINTS_DIR, "best_model.pth")
    
    if not os.path.exists(checkpoint_path):
        print(f"CẢNH BÁO: Không tìm thấy checkpoint tại {checkpoint_path}")
        print("Sử dụng model với random weights (chưa training)")
    else:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Đã load checkpoint từ: {checkpoint_path}")
        print(f"Epoch: {checkpoint['epoch']}")
        print(f"Validation Dice: {checkpoint['metrics'].get('dice', 0):.4f}")
    
    # Evaluation mode
    model.eval()
    
    # Metrics calculator
    metrics_calc = MetricsCalculator()
    
    # Tạo thư mục lưu kết quả test
    test_results_dir = os.path.join(config.VISUALIZATIONS_DIR, 'test_results')
    os.makedirs(test_results_dir, exist_ok=True)
    
    print("\n" + "="*80)
    print("BẮT ĐẦU TESTING")
    print("="*80)
    
    # Lưu kết quả từng bệnh nhân
    patient_results = []
    
    with torch.no_grad():
        pbar = tqdm(test_loader, desc='Testing')
        
        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            patient_ids = batch['patient_id']
            
            # Forward pass
            outputs = model(images)
            pred = outputs['output']
            pred_prob = torch.sigmoid(pred)
            
            # Tính metrics cho batch này
            metrics_calc.update(pred_prob, masks)
            
            # Tính metrics cho từng bệnh nhân
            for i in range(images.size(0)):
                patient_id = patient_ids[i]
                
                # Metrics cho bệnh nhân này
                from metrics import dice_score, iou_score, precision_score, recall_score
                
                dice = dice_score(pred_prob[i:i+1], masks[i:i+1])
                iou = iou_score(pred_prob[i:i+1], masks[i:i+1])
                precision = precision_score(pred_prob[i:i+1], masks[i:i+1])
                recall = recall_score(pred_prob[i:i+1], masks[i:i+1])
                
                patient_results.append({
                    'patient_id': patient_id,
                    'dice': dice,
                    'iou': iou,
                    'precision': precision,
                    'recall': recall
                })
                
                # In kết quả
                print(f"\n{patient_id}: Dice={dice:.4f}, IoU={iou:.4f}")
                
                # Visualize kết quả
                visualize_segmentation(
                    images[i], 
                    masks[i], 
                    pred_prob[i],
                    patient_id,
                    config,
                    epoch=0,  # Đặt epoch=0 cho test
                    slice_idx=None
                )
                
                # Lưu visualization vào thư mục test_results
                import shutil
                src = os.path.join(config.VISUALIZATIONS_DIR, 'segmentations', 'epoch_000', 
                                  f'{patient_id}_slice_*.png')
                import glob
                for file in glob.glob(src):
                    dst = os.path.join(test_results_dir, os.path.basename(file))
                    if os.path.exists(file):
                        shutil.move(file, dst)
    
    # Kết quả tổng hợp
    print("\n" + "="*80)
    print("KẾT QUẢ TESTING")
    print("="*80)
    
    avg_metrics = metrics_calc.get_metrics()
    
    print(f"\nKẾT QUẢ TRUNG BÌNH TRÊN {len(test_loader)} BỆNH NHÂN:")
    print(f"  Dice Score:  {avg_metrics['dice']:.4f}")
    print(f"  IoU Score:   {avg_metrics['iou']:.4f}")
    print(f"  Precision:   {avg_metrics['precision']:.4f}")
    print(f"  Recall:      {avg_metrics['recall']:.4f}")
    
    # Lưu kết quả chi tiết
    import json
    results_file = os.path.join(test_results_dir, 'test_results.json')
    results_data = {
        'average_metrics': avg_metrics,
        'patient_results': patient_results
    }
    
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results_data, f, indent=2, ensure_ascii=False)
    
    print(f"\nKết quả chi tiết đã được lưu tại: {results_file}")
    print(f"Visualizations đã được lưu tại: {test_results_dir}")
    
    # In top 5 và bottom 5 bệnh nhân theo Dice score
    sorted_results = sorted(patient_results, key=lambda x: x['dice'], reverse=True)
    
    print("\n" + "="*80)
    print("TOP 5 BỆNH NHÂN CÓ DICE SCORE CAO NHẤT:")
    print("="*80)
    for i, result in enumerate(sorted_results[:5], 1):
        print(f"{i}. {result['patient_id']}: Dice={result['dice']:.4f}, IoU={result['iou']:.4f}")
    
    print("\n" + "="*80)
    print("TOP 5 BỆNH NHÂN CÓ DICE SCORE THẤP NHẤT:")
    print("="*80)
    for i, result in enumerate(sorted_results[-5:], 1):
        print(f"{i}. {result['patient_id']}: Dice={result['dice']:.4f}, IoU={result['iou']:.4f}")
    
    print("\n" + "="*80)
    print("TESTING HOÀN THÀNH!")
    print("="*80)
    
    return avg_metrics, patient_results


if __name__ == "__main__":
    config = Config()
    
    # Test với best model
    avg_metrics, patient_results = test(config)
