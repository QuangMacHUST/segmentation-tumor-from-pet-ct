# 🚀 HƯỚNG DẪN NHANH - Quick Start Guide

## Bước 1: Cài đặt thư viện

```bash
pip install -r requirements.txt
```

**Lưu ý**: Bạn đã nói sẽ tự cài đặt, vậy hãy đảm bảo các thư viện sau đã được cài:
- torch >= 2.0.0
- pynrrd >= 1.0.0
- numpy, scipy, scikit-learn
- matplotlib, seaborn, tqdm

## Bước 2: Kiểm tra dữ liệu

Đảm bảo cấu trúc thư mục `data/` như sau:

```
data/
├── training/     # 137 bệnh nhân
│   ├── BN2240/
│   │   ├── 14 PET WB AC HD.nrrd
│   │   ├── 5 CTAC 3.75mm.nrrd
│   │   └── Segmentation.seg.nrrd
│   └── ...
└── test/        # 15 bệnh nhân
    └── ...
```

## Bước 3: (Tùy chọn) Xem dữ liệu sau preprocessing

Chạy lệnh sau để xem dữ liệu đã được xử lý như thế nào:

```bash
python visualize_data.py
```

Kết quả sẽ được lưu trong `results/visualizations/data_preprocessing/`:
- Ảnh CT, PET, Mask của các bệnh nhân
- Thống kê về phân phối giá trị CT, PET
- Tỉ lệ vùng tumor trong mask

## Bước 4: Điều chỉnh cấu hình (nếu cần)

Mở file `config.py` và điều chỉnh các tham số:

```python
# Nếu GPU bị hết bộ nhớ, giảm các giá trị sau:
BATCH_SIZE = 2              # Giảm xuống 1 nếu cần
PATCH_SIZE = (128, 128, 128)  # Giảm xuống (96, 96, 96) hoặc (64, 64, 64)
INIT_FEATURES = 32          # Giảm xuống 16 nếu cần

# Số epochs
NUM_EPOCHS = 100            # Có thể giảm xuống 50 để test nhanh

# Device
DEVICE = "cuda"             # Đổi thành "cpu" nếu không có GPU
```

## Bước 5: Bắt đầu training

```bash
python train.py
```

### Những gì bạn sẽ thấy:

1. **Console output**:
   ```
   ==================================================
   EPOCH 1/100
   ==================================================
   Epoch 1 [Train]: 100%|████████| 55/55 [05:23<00:00]
   Epoch 1 [Val]:   100%|████████| 14/14 [01:12<00:00]
   
   ==================================================
   KẾT QUẢ EPOCH 1
   ==================================================
   
   TRAINING LOSSES:
     Total Loss: 0.7234
     Dice Loss:  0.6123
     BCE Loss:   0.5234
     TopK Loss:  0.4123
   
   VALIDATION LOSSES:
     Total Loss: 0.6234
     Dice Loss:  0.5123
     BCE Loss:   0.4234
     TopK Loss:  0.3123
   
   TRAINING METRICS:
     Dice:      0.3877
     IoU:       0.2877
     Precision: 0.4123
     Recall:    0.3567
   
   VALIDATION METRICS:
     Dice:      0.4877
     IoU:       0.3877
     Precision: 0.5123
     Recall:    0.4567
   ```

2. **Files được tạo**:
   ```
   results/
   ├── checkpoints/
   │   ├── best_model.pth                    # Model tốt nhất
   │   ├── checkpoint_epoch_005.pth          # Checkpoint mỗi 5 epochs
   │   ├── checkpoint_epoch_010.pth
   │   └── ...
   ├── logs/
   │   └── training_log.json                 # Log chi tiết JSON
   └── visualizations/
       ├── loss_plots/
       │   ├── losses_epoch_001.png          # Đồ thị loss
       │   ├── losses_epoch_002.png
       │   └── ...
       ├── metrics_plots/
       │   ├── metrics_epoch_001.png         # Đồ thị metrics
       │   └── ...
       └── segmentations/
           ├── epoch_005/                     # Ảnh segmentation mỗi 5 epochs
           │   ├── BN2240_slice_64.png
           │   └── ...
           └── epoch_010/
               └── ...
   ```

## Bước 6: Theo dõi training

### Cách 1: Xem console
Training sẽ in kết quả mỗi epoch trực tiếp trên console.

### Cách 2: Xem đồ thị
Mở các file PNG trong `results/visualizations/`:
- `loss_plots/` - Xem 4 đồ thị loss (Total, Dice, BCE, TopK)
- `metrics_plots/` - Xem đồ thị Dice và IoU

### Cách 3: Xem log JSON
File `results/logs/training_log.json` chứa tất cả thông tin chi tiết.

## Bước 7: Test model

Sau khi training xong, test model trên test set:

```bash
python test.py
```

Kết quả sẽ hiển thị:
- Dice, IoU, Precision, Recall trung bình trên 15 bệnh nhân test
- Top 5 bệnh nhân có kết quả tốt nhất và thấp nhất
- Ảnh segmentation cho từng bệnh nhân

Kết quả lưu tại: `results/visualizations/test_results/`

## 🎯 Tips và Lưu ý

### 1. Nếu bị lỗi Out of Memory (OOM)
```python
# Trong config.py, giảm các giá trị sau:
BATCH_SIZE = 1              # Từ 2 xuống 1
PATCH_SIZE = (96, 96, 96)   # Từ 128 xuống 96
INIT_FEATURES = 16          # Từ 32 xuống 16
```

### 2. Nếu muốn training nhanh hơn (để test)
```python
NUM_EPOCHS = 20             # Từ 100 xuống 20
SAVE_INTERVAL = 2           # Lưu mỗi 2 epochs thay vì 5
VIS_INTERVAL = 2            # Visualize mỗi 2 epochs
```

### 3. Nếu không có GPU
```python
DEVICE = "cpu"
BATCH_SIZE = 1
PATCH_SIZE = (64, 64, 64)
```
**Chú ý**: Training trên CPU sẽ rất chậm (có thể mất vài ngày)

### 4. Tạm dừng và tiếp tục training
Nếu muốn dừng training và tiếp tục sau:
1. Nhấn `Ctrl+C` để dừng
2. Model tự động lưu checkpoint mỗi 5 epochs
3. Để tiếp tục, sửa trong `train.py`:
   ```python
   # Load checkpoint và tiếp tục
   start_epoch, _, _ = load_checkpoint(model, optimizer, config)
   for epoch in range(start_epoch + 1, config.NUM_EPOCHS + 1):
       # ...
   ```

### 5. Monitoring trong khi training
Mở thêm terminal/command prompt và chạy:
```bash
# Xem log real-time
type results\logs\training_log.json  # Windows
cat results/logs/training_log.json   # Linux/Mac
```

## 📊 Kỳ vọng kết quả

Với dataset này, kỳ vọng sau khi training:

- **Epoch 1-10**: Dice ~0.3-0.5 (model đang học)
- **Epoch 20-50**: Dice ~0.6-0.7 (model đang hội tụ)
- **Epoch 50-100**: Dice ~0.75-0.85 (model đã ổn định)

**Kết quả tốt**: Validation Dice > 0.75, IoU > 0.65

## ⏱️ Thời gian ước tính

Với GPU (RTX 3080/3090):
- 1 epoch: ~5-10 phút
- 100 epochs: ~8-16 giờ

Với GPU yếu hơn (GTX 1060/1070):
- 1 epoch: ~15-20 phút
- 100 epochs: ~25-33 giờ

Với CPU:
- 1 epoch: ~2-3 giờ
- 100 epochs: ~8-12 ngày (không khuyến nghị)

## 🐛 Troubleshooting

### Lỗi: "CUDA out of memory"
➜ Giảm `BATCH_SIZE`, `PATCH_SIZE`, hoặc `INIT_FEATURES` trong `config.py`

### Lỗi: "No module named 'nrrd'"
➜ Chạy: `pip install pynrrd`

### Lỗi: "Không tìm thấy file CT/PET"
➜ Kiểm tra tên file trong thư mục bệnh nhân có chứa "CT", "PET", "SEGMENTATION"

### Training quá chậm
➜ Giảm `NUM_EPOCHS`, tăng `LEARNING_RATE`, hoặc dùng GPU mạnh hơn

### Dice score không tăng
➜ Kiểm tra learning rate, có thể tăng lên `2e-4` hoặc giảm xuống `5e-5`

## 📚 Đọc thêm

- Xem `README.md` để hiểu chi tiết về kiến trúc và cấu hình
- Xem code trong từng file để tùy chỉnh theo nhu cầu
- Tham khảo paper nnU-Net: https://arxiv.org/abs/1809.10486

---

**Chúc bạn training thành công! 🎉**
