"""
Kiến trúc NN-UNet cho segmentation 3D
"""
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Block gồm 2 convolution layers với batch norm và ReLU"""
    
    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.conv(x)


class EncoderBlock(nn.Module):
    """Encoder block với convolution và downsampling"""
    
    def __init__(self, in_channels, out_channels):
        super(EncoderBlock, self).__init__()
        self.conv = ConvBlock(in_channels, out_channels)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
    
    def forward(self, x):
        x_conv = self.conv(x)
        x_pool = self.pool(x_conv)
        return x_conv, x_pool


class DecoderBlock(nn.Module):
    """Decoder block với upsampling và concatenation"""
    
    def __init__(self, in_channels, out_channels):
        super(DecoderBlock, self).__init__()
        self.up = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = ConvBlock(out_channels * 2, out_channels)
    
    def forward(self, x, skip):
        x = self.up(x)
        # Đảm bảo kích thước khớp nhau để concatenate
        if x.shape != skip.shape:
            diff_d = skip.shape[2] - x.shape[2]
            diff_h = skip.shape[3] - x.shape[3]
            diff_w = skip.shape[4] - x.shape[4]
            x = nn.functional.pad(x, [diff_w // 2, diff_w - diff_w // 2,
                                     diff_h // 2, diff_h - diff_h // 2,
                                     diff_d // 2, diff_d - diff_d // 2])
        x = torch.cat([skip, x], dim=1)
        x = self.conv(x)
        return x


class NNUNet(nn.Module):
    """
    NN-UNet architecture cho 3D segmentation
    Dựa trên kiến trúc U-Net với các cải tiến từ nnU-Net
    """
    
    def __init__(self, in_channels=2, out_channels=1, init_features=32):
        super(NNUNet, self).__init__()
        
        features = init_features
        
        # Encoder
        self.encoder1 = EncoderBlock(in_channels, features)
        self.encoder2 = EncoderBlock(features, features * 2)
        self.encoder3 = EncoderBlock(features * 2, features * 4)
        self.encoder4 = EncoderBlock(features * 4, features * 8)
        
        # Bottleneck
        self.bottleneck = ConvBlock(features * 8, features * 16)
        
        # Decoder
        self.decoder4 = DecoderBlock(features * 16, features * 8)
        self.decoder3 = DecoderBlock(features * 8, features * 4)
        self.decoder2 = DecoderBlock(features * 4, features * 2)
        self.decoder1 = DecoderBlock(features * 2, features)
        
        # Output
        self.output = nn.Conv3d(features, out_channels, kernel_size=1)
        
        # Deep supervision outputs (cho nnU-Net)
        self.ds_output4 = nn.Conv3d(features * 8, out_channels, kernel_size=1)
        self.ds_output3 = nn.Conv3d(features * 4, out_channels, kernel_size=1)
        self.ds_output2 = nn.Conv3d(features * 2, out_channels, kernel_size=1)
        
    def forward(self, x):
        # Encoder path
        skip1, x = self.encoder1(x)
        skip2, x = self.encoder2(x)
        skip3, x = self.encoder3(x)
        skip4, x = self.encoder4(x)
        
        # Bottleneck
        x = self.bottleneck(x)
        
        # Decoder path
        x = self.decoder4(x, skip4)
        ds4 = self.ds_output4(x)
        
        x = self.decoder3(x, skip3)
        ds3 = self.ds_output3(x)
        
        x = self.decoder2(x, skip2)
        ds2 = self.ds_output2(x)
        
        x = self.decoder1(x, skip1)
        
        # Output final
        output = self.output(x)
        
        # Trả về output chính và deep supervision outputs
        return {
            'output': output,
            'ds_outputs': [ds2, ds3, ds4]
        }
    
    def predict(self, x):
        """Forward pass cho inference (chỉ lấy output chính)"""
        with torch.no_grad():
            result = self.forward(x)
            return torch.sigmoid(result['output'])


def count_parameters(model):
    """Đếm số parameters của model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model(config):
    """Tạo model từ config"""
    model = NNUNet(
        in_channels=config.IN_CHANNELS,
        out_channels=config.OUT_CHANNELS,
        init_features=config.INIT_FEATURES
    )
    
    num_params = count_parameters(model)
    print(f"\nNN-UNet model được tạo với {num_params:,} parameters")
    
    return model


if __name__ == "__main__":
    # Test model
    model = NNUNet(in_channels=2, out_channels=1, init_features=32)
    x = torch.randn(1, 2, 128, 128, 128)
    result = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {result['output'].shape}")
    print(f"Deep supervision outputs: {[ds.shape for ds in result['ds_outputs']]}")
    print(f"Total parameters: {count_parameters(model):,}")
