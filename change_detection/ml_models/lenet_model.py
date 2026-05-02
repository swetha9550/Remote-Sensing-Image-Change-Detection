import torch
import torch.nn as nn
import torch.nn.functional as F

class ChannelSpatialDifferenceWeighting(nn.Module):
    """CSDW Module for bi-temporal feature aggregation"""
    def __init__(self, channels):
        super().__init__()
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 4, 1),
            nn.ReLU(),
            nn.Conv2d(channels // 4, channels, 1),
            nn.Sigmoid()
        )
        
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3),
            nn.Sigmoid()
        )
    
    def forward(self, x1, x2):
        # Channel-wise difference
        diff_channel = torch.abs(x1 - x2)
        channel_weight = self.channel_attention(diff_channel)
        
        # Spatial difference
        diff_spatial = torch.cat([
            torch.max(diff_channel, dim=1, keepdim=True)[0],
            torch.mean(diff_channel, dim=1, keepdim=True)
        ], dim=1)
        spatial_weight = self.spatial_attention(diff_spatial)
        
        # Weighted features
        weighted_diff = diff_channel * channel_weight * spatial_weight
        return weighted_diff

class LENet(nn.Module):
    """Simplified LENet for Change Detection"""
    def __init__(self, in_channels=3, num_classes=2):
        super().__init__()
        
        # Encoder
        self.encoder1 = self._make_layer(in_channels, 64)
        self.encoder2 = self._make_layer(64, 128)
        self.encoder3 = self._make_layer(128, 256)
        self.encoder4 = self._make_layer(256, 512)
        
        # CSDW modules
        self.csdw1 = ChannelSpatialDifferenceWeighting(64)
        self.csdw2 = ChannelSpatialDifferenceWeighting(128)
        self.csdw3 = ChannelSpatialDifferenceWeighting(256)
        self.csdw4 = ChannelSpatialDifferenceWeighting(512)
        
        # Decoder
        self.decoder4 = self._make_decoder_layer(512, 256)
        self.decoder3 = self._make_decoder_layer(256, 128)
        self.decoder2 = self._make_decoder_layer(128, 64)
        self.decoder1 = self._make_decoder_layer(64, 32)
        
        # Final classification
        self.final = nn.Conv2d(32, num_classes, 1)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
    
    def _make_layer(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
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
        e14 = self.encoder4(self.pool(e13))
        
        # Encoder for time2
        e21 = self.encoder1(x2)
        e22 = self.encoder2(self.pool(e21))
        e23 = self.encoder3(self.pool(e22))
        e24 = self.encoder4(self.pool(e23))
        
        # CSDW difference features
        diff1 = self.csdw1(e11, e21)
        diff2 = self.csdw2(e12, e22)
        diff3 = self.csdw3(e13, e23)
        diff4 = self.csdw4(e14, e24)
        
        # Decoder with skip connections
        d4 = self.decoder4(diff4)
        d3 = self.decoder3(self.upsample(d4) + diff3)
        d2 = self.decoder2(self.upsample(d3) + diff2)
        d1 = self.decoder1(self.upsample(d2) + diff1)
        
        # Final output
        out = self.final(d1)
        return out
