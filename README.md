# Segmentation Khối U từ Ảnh PET-CT với NN-UNet

Dự án này sử dụng kiến trúc NN-UNet để phân đoạn khối u từ ảnh PET-CT.

> 🚀 **Bắt đầu nhanh?** Xem [QUICK_START.md](QUICK_START.md) để chạy ngay!

## 📋 Tổng quan

- **Model**: NN-UNet (3D U-Net với các cải tiến)
- **Input**: 2 channels (CT + PET)
- **Output**: Binary segmentation mask
- **Loss Functions**: 
  - Dice Loss (50%)
  - BCE Loss (30%)
  - TopK Loss (20%)
- **Metrics**: Dice Score, IoU Score, Precision, Recall

## 📁 Cấu trúc dữ liệu

```
data/
├── training/          # 137 bệnh nhân
│   ├── BN2240/
│   │   ├── 14 PET WB AC HD.nrrd      # File PET
│   │   ├── 5 CTAC 3.75mm.nrrd        # File CT
│   │   └── Segmentation.seg.nrrd     # File segmentation mask
│   └── ...
└── test/             # 15 bệnh nhân
    └── ...
```

## 🚀 Cài đặt

1. Cài đặt các thư viện cần thiết:
```bash
pip install -r requirements.txt
```

## 🎯 Sử dụng

### 1. Visualize dữ liệu (khuyến nghị chạy trước)
```bash
python visualize_data.py
```

### 2. Training
```bash
python train.py
```

### 3. Testing
```bash
python test.py
```

### Các tham số có thể điều chỉnh trong `config.py`:

```python
BATCH_SIZE = 2              # Batch size
NUM_EPOCHS = 100            # Số epochs
LEARNING_RATE = 1e-4        # Learning rate
PATCH_SIZE = (128, 128, 128)  # Kích thước patch 3D
INIT_FEATURES = 32          # Số features ban đầu của model

# Trọng số loss
DICE_WEIGHT = 0.5
BCE_WEIGHT = 0.3
TOPK_WEIGHT = 0.2
TOPK_RATIO = 0.5           # TopK sẽ lấy 50% pixels có loss cao nhất
```

## 📊 Kết quả

Sau khi training, các kết quả sẽ được lưu trong thư mục `results/`:

```
results/
├── checkpoints/              # Model checkpoints
│   ├── best_model.pth
│   └── checkpoint_epoch_XXX.pth
├── logs/                     # Training logs (JSON)
│   └── training_log.json
└── visualizations/           # Hình ảnh visualization
    ├── loss_plots/          # Đồ thị loss
    ├── metrics_plots/       # Đồ thị metrics (Dice, IoU)
    └── segmentations/       # Ảnh segmentation qua các epochs
        └── epoch_XXX/
```

### Các thông tin được hiển thị trong quá trình training:

1. **Loss theo từng epoch**:
   - Total Loss
   - Dice Loss
   - BCE Loss
   - TopK Loss
   - (Cả training và validation)

2. **Metrics theo từng epoch**:
   - Dice Score
   - IoU Score
   - Precision
   - Recall
   - (Cả training và validation)

3. **Đồ thị**:
   - Đồ thị loss (4 đồ thị: Total, Dice, BCE, TopK)
   - Đồ thị metrics (Dice và IoU)

4. **Visualization Segmentation**:
   - Hiển thị CT, PET, Ground Truth, Prediction
   - So sánh kết quả segmentation với ground truth
   - Được tạo mỗi 5 epochs

## 🏗️ Kiến trúc Model

**NN-UNet** bao gồm:
- **Encoder**: 4 blocks với MaxPooling
- **Bottleneck**: ConvBlock tại điểm sâu nhất
- **Decoder**: 4 blocks với Upsampling và skip connections
- **Deep Supervision**: Outputs phụ từ các decoder levels

**Tổng số parameters**: ~50M (tùy thuộc vào `INIT_FEATURES`)

## 📝 Files chính

- `config.py`: Cấu hình training
- `dataset.py`: Dataset loader và data preprocessing
- `model.py`: Kiến trúc NN-UNet
- `losses.py`: Các hàm loss (Dice, BCE, TopK)
- `metrics.py`: Các metrics đánh giá (Dice, IoU)
- `train.py`: Script training chính
- `utils.py`: Các hàm tiện ích (visualization, checkpoint, logging)

## 💡 Lưu ý

1. **GPU Memory**: Model 3D tốn nhiều bộ nhớ. Nếu gặp lỗi OOM (Out of Memory):
   - Giảm `BATCH_SIZE`
   - Giảm `PATCH_SIZE`
   - Giảm `INIT_FEATURES`

2. **Training Time**: 
   - Mỗi epoch có thể mất 5-15 phút tùy thuộc vào GPU
   - Toàn bộ 100 epochs có thể mất 8-24 giờ

3. **Data Augmentation**: 
   - Random flip, rotation, intensity shift
   - Có thể tắt bằng cách set `USE_AUGMENTATION = False` trong config

4. **Deep Supervision**: 
   - Model có sử dụng deep supervision outputs
   - Hiện tại chưa được tính vào loss (có thể thêm sau)

## 📈 Theo dõi Training

Bạn có thể theo dõi training qua:
1. **Console output**: Hiển thị loss và metrics mỗi epoch
2. **Training log JSON**: File `results/logs/training_log.json`
3. **Đồ thị**: Tự động cập nhật trong `results/visualizations/`

## 🎓 Tham khảo

- [nnU-Net Paper](https://arxiv.org/abs/1809.10486)
- [U-Net Paper](https://arxiv.org/abs/1505.04597)

---

**Tác giả**: AI Assistant  
**Ngày tạo**: 2026-01-31
