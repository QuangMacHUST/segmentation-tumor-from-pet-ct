"""
Dataset loader cho dữ liệu PET-CT segmentation
"""
import os
import numpy as np
import nrrd
import torch
from torch.utils.data import Dataset
from scipy import ndimage
from sklearn.model_selection import train_test_split


class PETCTDataset(Dataset):
    """Dataset cho ảnh PET-CT và segmentation mask"""
    
    def __init__(self, data_dir, patient_ids, patch_size=(128, 128, 128), 
                 augmentation=False, is_training=True):
        """
        Args:
            data_dir: Đường dẫn tới thư mục chứa dữ liệu (training hoặc test)
            patient_ids: Danh sách ID bệnh nhân
            patch_size: Kích thước patch cắt từ volume
            augmentation: Có sử dụng data augmentation không
            is_training: Chế độ training hay test
        """
        self.data_dir = data_dir
        self.patient_ids = patient_ids
        self.patch_size = patch_size
        self.augmentation = augmentation
        self.is_training = is_training
        
        print(f"Khởi tạo dataset với {len(self.patient_ids)} bệnh nhân")
        
    def __len__(self):
        return len(self.patient_ids)
    
    def __getitem__(self, idx):
        patient_id = self.patient_ids[idx]
        patient_dir = os.path.join(self.data_dir, patient_id)
        
        # Tìm các file trong thư mục bệnh nhân
        files = os.listdir(patient_dir)
        
        # Tìm file CT (chứa chữ "CT" và không phải Segmentation)
        ct_file = None
        for f in files:
            if "CT" in f.upper() and "SEGMENTATION" not in f.upper() and f.endswith(".nrrd"):
                ct_file = os.path.join(patient_dir, f)
                break
        
        # Tìm file PET (chứa chữ "PET")
        pet_file = None
        for f in files:
            if "PET" in f.upper() and f.endswith(".nrrd"):
                pet_file = os.path.join(patient_dir, f)
                break
        
        # Tìm file Segmentation
        seg_file = None
        for f in files:
            if "SEGMENTATION" in f.upper() and f.endswith(".nrrd"):
                seg_file = os.path.join(patient_dir, f)
                break
        
        if ct_file is None or pet_file is None or seg_file is None:
            raise ValueError(f"Không tìm thấy đầy đủ file cho bệnh nhân {patient_id}")
        
        # Đọc dữ liệu NRRD
        ct_data, ct_header = nrrd.read(ct_file)
        pet_data, pet_header = nrrd.read(pet_file)
        seg_data, seg_header = nrrd.read(seg_file)
        
        # Chuẩn hóa kích thước (đảm bảo tất cả có cùng shape)
        ct_data, pet_data, seg_data = self._align_volumes(ct_data, pet_data, seg_data)
        
        # Tiền xử lý
        ct_data = self._normalize_ct(ct_data)
        pet_data = self._normalize_pet(pet_data)
        seg_data = self._binarize_mask(seg_data)
        
        # Kết hợp CT và PET thành 2 channels
        image = np.stack([ct_data, pet_data], axis=0)  # Shape: (2, D, H, W)
        mask = seg_data[np.newaxis, ...]  # Shape: (1, D, H, W)
        
        # Cắt patch ngẫu nhiên nếu là training
        if self.is_training:
            image, mask = self._random_crop(image, mask)
        else:
            # Với test, resize về kích thước cố định
            image, mask = self._resize_volumes(image, mask)
        
        # Data augmentation
        if self.augmentation and self.is_training:
            image, mask = self._augment(image, mask)
        
        # Chuyển sang tensor
        image = torch.from_numpy(image).float()
        mask = torch.from_numpy(mask).float()
        
        return {
            'image': image,
            'mask': mask,
            'patient_id': patient_id
        }
    
    def _align_volumes(self, ct, pet, seg):
        """Căn chỉnh kích thước các volume"""
        # Lấy shape nhỏ nhất
        min_shape = np.minimum(np.minimum(ct.shape, pet.shape), seg.shape)
        
        # Crop về cùng kích thước
        ct = ct[:min_shape[0], :min_shape[1], :min_shape[2]]
        pet = pet[:min_shape[0], :min_shape[1], :min_shape[2]]
        seg = seg[:min_shape[0], :min_shape[1], :min_shape[2]]
        
        return ct, pet, seg
    
    def _normalize_ct(self, ct_data):
        """Chuẩn hóa CT (HU units)"""
        # Clip về range [-1000, 1000] HU
        ct_data = np.clip(ct_data, -1000, 1000)
        # Normalize về [-1, 1]
        ct_data = (ct_data - (-1000)) / (1000 - (-1000)) * 2 - 1
        return ct_data
    
    def _normalize_pet(self, pet_data):
        """Chuẩn hóa PET (SUV values)"""
        # Z-score normalization
        mean = np.mean(pet_data)
        std = np.std(pet_data)
        if std > 0:
            pet_data = (pet_data - mean) / std
        return pet_data
    
    def _binarize_mask(self, mask):
        """Chuyển mask về binary (0 và 1)"""
        mask = (mask > 0).astype(np.float32)
        return mask
    
    def _random_crop(self, image, mask):
        """Cắt patch ngẫu nhiên từ volume"""
        _, d, h, w = image.shape
        pd, ph, pw = self.patch_size
        
        # Nếu volume nhỏ hơn patch size, pad thêm
        if d < pd or h < ph or w < pw:
            pad_d = max(0, pd - d)
            pad_h = max(0, ph - h)
            pad_w = max(0, pw - w)
            
            image = np.pad(image, ((0, 0), (0, pad_d), (0, pad_h), (0, pad_w)), 
                          mode='constant', constant_values=0)
            mask = np.pad(mask, ((0, 0), (0, pad_d), (0, pad_h), (0, pad_w)), 
                         mode='constant', constant_values=0)
            d, h, w = d + pad_d, h + pad_h, w + pad_w
        
        # Random crop
        start_d = np.random.randint(0, max(1, d - pd + 1))
        start_h = np.random.randint(0, max(1, h - ph + 1))
        start_w = np.random.randint(0, max(1, w - pw + 1))
        
        image = image[:, start_d:start_d+pd, start_h:start_h+ph, start_w:start_w+pw]
        mask = mask[:, start_d:start_d+pd, start_h:start_h+ph, start_w:start_w+pw]
        
        return image, mask
    
    def _resize_volumes(self, image, mask):
        """Resize volumes về kích thước cố định"""
        c, d, h, w = image.shape
        pd, ph, pw = self.patch_size
        
        zoom_factors = [1, pd/d, ph/h, pw/w]
        image = ndimage.zoom(image, zoom_factors, order=1)
        mask = ndimage.zoom(mask, zoom_factors, order=0)
        
        return image, mask
    
    def _augment(self, image, mask):
        """Data augmentation"""
        # Random flip theo các trục
        if np.random.random() > 0.5:
            image = np.flip(image, axis=1).copy()
            mask = np.flip(mask, axis=1).copy()
        
        if np.random.random() > 0.5:
            image = np.flip(image, axis=2).copy()
            mask = np.flip(mask, axis=2).copy()
        
        if np.random.random() > 0.5:
            image = np.flip(image, axis=3).copy()
            mask = np.flip(mask, axis=3).copy()
        
        # Random rotation 90 độ
        if np.random.random() > 0.5:
            k = np.random.randint(1, 4)
            image = np.rot90(image, k, axes=(2, 3)).copy()
            mask = np.rot90(mask, k, axes=(2, 3)).copy()
        
        # Random intensity shift cho mỗi channel
        if np.random.random() > 0.5:
            for c in range(image.shape[0]):
                shift = np.random.uniform(-0.1, 0.1)
                image[c] = image[c] + shift
        
        # Random scaling
        if np.random.random() > 0.5:
            for c in range(image.shape[0]):
                scale = np.random.uniform(0.9, 1.1)
                image[c] = image[c] * scale
        
        return image, mask


def get_patient_ids(data_dir):
    """Lấy danh sách ID bệnh nhân từ thư mục"""
    patient_ids = []
    for item in os.listdir(data_dir):
        item_path = os.path.join(data_dir, item)
        if os.path.isdir(item_path):
            patient_ids.append(item)
    return sorted(patient_ids)


def create_data_loaders(config):
    """Tạo data loaders cho training và validation"""
    # Lấy danh sách bệnh nhân từ thư mục training
    train_patient_ids = get_patient_ids(config.TRAIN_DIR)
    
    # Chia train/val (80/20)
    train_ids, val_ids = train_test_split(
        train_patient_ids, 
        test_size=0.2, 
        random_state=config.SEED
    )
    
    print(f"\nSố bệnh nhân training: {len(train_ids)}")
    print(f"Số bệnh nhân validation: {len(val_ids)}")
    
    # Tạo datasets
    train_dataset = PETCTDataset(
        config.TRAIN_DIR,
        train_ids,
        patch_size=config.PATCH_SIZE,
        augmentation=config.USE_AUGMENTATION,
        is_training=True
    )
    
    val_dataset = PETCTDataset(
        config.TRAIN_DIR,
        val_ids,
        patch_size=config.PATCH_SIZE,
        augmentation=False,
        is_training=False
    )
    
    # Tạo data loaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )
    
    return train_loader, val_loader


def create_test_loader(config):
    """Tạo data loader cho test set"""
    test_patient_ids = get_patient_ids(config.TEST_DIR)
    
    print(f"\nSố bệnh nhân test: {len(test_patient_ids)}")
    
    test_dataset = PETCTDataset(
        config.TEST_DIR,
        test_patient_ids,
        patch_size=config.PATCH_SIZE,
        augmentation=False,
        is_training=False
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )
    
    return test_loader
