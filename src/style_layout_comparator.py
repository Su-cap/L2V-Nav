import torch
import torch.nn as nn
import torch.nn.functional as F

def conv_bn_relu(in_channels, out_channels, kernel_size=3, stride=1, padding=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True)
    )

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
    
    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += residual
        out = self.relu(out)
        return out

class StyleLayoutComparator(nn.Module):
    """
    Outputs separate style and layout embeddings.
    """
    def __init__(self, in_channels=3, feature_dim=256):
        super(StyleLayoutComparator, self).__init__()
        
        self.conv1 = conv_bn_relu(in_channels, 64, stride=2) 
        self.conv2 = conv_bn_relu(64, 128)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.res1 = ResidualBlock(128)
        
        self.conv3 = conv_bn_relu(128, 256)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.conv4 = conv_bn_relu(256, 512)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.res2 = ResidualBlock(512)
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        self.style_head = nn.Sequential(
            nn.Linear(512, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, feature_dim)
        )
        
        self.layout_head = nn.Sequential(
            nn.Linear(512, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, feature_dim)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.pool1(x)
        x = self.res1(x)
        x = self.conv3(x)
        x = self.pool2(x)
        x = self.conv4(x)
        x = self.pool3(x)
        x = self.res2(x)
        x = self.global_pool(x)
        feat = x.view(x.size(0), -1)
        
        z_style = self.style_head(feat)
        z_layout = self.layout_head(feat)
        
        z_style = F.normalize(z_style, p=2, dim=1)
        z_layout = F.normalize(z_layout, p=2, dim=1)
        
        return z_style, z_layout
