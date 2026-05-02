import torch
import torch.nn as nn
import torch.nn.functional as F

class LENetLite(nn.Module):
    """Lightweight version of LENet - 3x faster"""
    def __init__(self, in_channels=3, num_classes=2):
        super().__init__()
        
        # Simplified encoder (fewer layers)
        self.encoder1 = self._make_layer(in_channels, 32)
        self.encoder2 = self._make_layer(32, 64)
        self.encoder3 = self._make_layer(64, 128)
        
        # Simplified decoder
        self.decoder3 = self._make_decoder_layer(128, 64)
        self.decoder2 = self._make_decoder_layer(64, 32)
        self.decoder1 = self._make_decoder_layer(32, 16)
        
        # Final classification
        self.final = nn.Conv2d(16, num_classes, 1)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
    
    def _make_layer(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    
    def _make_decoder_layer(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x1, x2):
        # Encoder for time1
        e11 = self.encoder1(x1)
        e12 = self.encoder2(self.pool(e11))
        e13 = self.encoder3(self.pool(e12))
        
        # Encoder for time2
        e21 = self.encoder1(x2)
        e22 = self.encoder2(self.pool(e21))
        e23 = self.encoder3(self.pool(e22))
        
        # Simple difference
        diff3 = torch.abs(e13 - e23)
        diff2 = torch.abs(e12 - e22)
        diff1 = torch.abs(e11 - e21)
        
        # Decoder
        d3 = self.decoder3(diff3)
        d2 = self.decoder2(self.upsample(d3) + diff2)
        d1 = self.decoder1(self.upsample(d2) + diff1)
        
        # Final output
        out = self.final(d1)
        return out
