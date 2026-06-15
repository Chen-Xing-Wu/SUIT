import torch
import torch.nn as nn
import torch.nn.functional as F

class SpectralFusion(nn.Module):
    """下采样时的光谱特征融合模块"""
    def __init__(self, in_channels, orig_channels):
        super().__init__()
        self.orig_conv = nn.Sequential(
            nn.Conv2d(orig_channels, in_channels//4, 1),
            nn.BatchNorm2d(in_channels//4),
            nn.ReLU(inplace=False)  # Changed to inplace=False
        )
        self.current_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels//4, 1),
            nn.BatchNorm2d(in_channels//4)
        )
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(in_channels//2, in_channels, 3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=False)  # Changed to inplace=False
        )
        
    def forward(self, x, orig_spectral):
        # 原始光谱特征处理
        orig_feat = self.orig_conv(orig_spectral)
        orig_feat = F.interpolate(orig_feat, size=x.shape[2:], mode='nearest')
        
        # 当前特征处理
        curr_feat = self.current_conv(x)
        
        # 特征融合
        fused = torch.cat([orig_feat, curr_feat], dim=1)
        return self.fusion_conv(fused)

class ImprovedSpectralBlock(nn.Module):
    """改进的光谱残差块（带跨层连接）"""
    def __init__(self, in_channels, out_channels, stride=1, orig_channels=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels//4, 1)
        self.bn1 = nn.BatchNorm2d(out_channels//4)
        
        self.conv2 = nn.Conv2d(out_channels//4, out_channels//4, 
                              3, stride=stride, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels//4)
        
        self.conv3 = nn.Conv2d(out_channels//4, out_channels, 1)
        self.bn3 = nn.BatchNorm2d(out_channels)
        
        # 只有在下采样时需要融合原始光谱
        self.use_fusion = (stride > 1) and (orig_channels is not None)
        if self.use_fusion:
            self.fusion = SpectralFusion(out_channels, orig_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 
                         1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )
        self.dropout1 = nn.Dropout(0.2)
        self.dropout2 = nn.Dropout(0.2)
    def forward(self, x, orig_spectral=None):
        residual = self.shortcut(x)
        
        out = F.relu(self.bn1(self.conv1(x)), inplace=False)  # Changed to inplace=False
        out = self.dropout1(out)
        out = F.relu(self.bn2(self.conv2(out)), inplace=False)  # Changed to inplace=False
        out = self.dropout2(out)
        out = self.bn3(self.conv3(out))
        
        if self.use_fusion:
            out = self.fusion(out, orig_spectral)
        
        out = out + residual  # Changed to non-inplace addition
        return F.relu(out, inplace=False)  # Changed to inplace=False

class EnhancedSpecResNet(nn.Module):
    def __init__(self):
        super().__init__()
        
        # 初始处理（保持空间分辨率）
        self.conv1 = nn.Sequential(
            nn.Conv2d(25, 24, 3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=False)  # Changed to inplace=False
        )
        
        # 残差阶段设计
        self.layer1 = self._make_layer(24, 24, 3, stride=1)  # 阶段1不降采样
        self.layer2 = self._make_layer(24, 48, 4, stride=2)   # 第一次下采样
        self.layer3 = self._make_layer(48, 96, 6, stride=2)  # 第二次下采样
        self.layer4 = self._make_layer(96, 192, 3, stride=2) # 最终下采样
        
        # 多光谱分辨率特征融合
        self.pyramid_fusion = nn.Sequential(
            nn.Conv2d(360, 256, 1),  # 融合各阶段特征,24+48+96+192
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=False)  # Changed to inplace=False
        )

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        # 第一个块处理下采样
        layers.append(ImprovedSpectralBlock(
            in_channels, out_channels, stride, 
            orig_channels=24 if stride>1 else None
        ))
        
        # 后续块保持维度
        for _ in range(1, blocks):
            layers.append(ImprovedSpectralBlock(
                out_channels, out_channels, stride=1
            ))
        return nn.ModuleList(layers)  # Changed to ModuleList for proper layer registration

    def forward(self, x):
        # 初始特征提取
        out = self.conv1(x)

        # 保存原始光谱特征
        orig_spectral = out.clone()  
        
        # 阶段1
        out1 = out
        for block in self.layer1:
            out1 = block(out1)

        # 阶段2
        out2 = out1
        for i, block in enumerate(self.layer2):
            if i == 0 and block.use_fusion:
                out2 = block(out2, orig_spectral)
            else:
                out2 = block(out2)

        # 阶段3
        out3 = out2
        for i, block in enumerate(self.layer3):
            if i == 0 and block.use_fusion:
                out3 = block(out3, orig_spectral)
            else:
                out3 = block(out3)

        # 阶段4
        out4 = out3
        for i, block in enumerate(self.layer4):
            if i == 0 and block.use_fusion:
                out4 = block(out4, orig_spectral)
            else:
                out4 = block(out4)
        
        # 多尺度光谱特征融合
        out1_up = F.interpolate(out1, size=out4.shape[2:], mode='bilinear')
        out2_up = F.interpolate(out2, size=out4.shape[2:], mode='bilinear')
        out3_up = F.interpolate(out3, size=out4.shape[2:], mode='bilinear')
            
        pyramid = torch.cat([out4, out3_up, out2_up, out1_up], dim=1)
        fused = self.pyramid_fusion(pyramid)
        
        return fused

def build_Spectralfeature(settings):
    return EnhancedSpecResNet()