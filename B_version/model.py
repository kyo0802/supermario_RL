import torch.nn as nn

# 基本卷積區塊。is_BN 決定是否在卷積與激活函數之間加入批次正規化。
class Basic_C2D_Block(nn.Module):
    def __init__(self, in_dim, out_dim, k_size, stride, is_BN):
        super(Basic_C2D_Block, self).__init__()
        self.conv_1 = nn.Conv2d(
            in_dim, out_dim, kernel_size=k_size, stride=stride, padding=k_size // 2
        )
        self.bn_1 = nn.BatchNorm2d(out_dim) if is_BN else nn.Identity()
        self.lrelu = nn.LeakyReLU(inplace=False)

    def forward(self, x):
        y = self.conv_1(x)
        y = self.bn_1(y)
        return self.lrelu(y)

# 殘差區塊。主路徑的第一層可改變通道數與空間尺寸，後續卷積維持相同形狀。
class Res_C2D_Block(nn.Module):
    def __init__(self, in_dim, out_dim, num_blocks, stride=1):
        super(Res_C2D_Block, self).__init__()

        layers = []
        for i in range(num_blocks):
            layers.append(
                Basic_C2D_Block(
                    in_dim=in_dim if i == 0 else out_dim,
                    out_dim=out_dim,
                    k_size=3,
                    stride=stride if i == 0 else 1,
                    is_BN=False,
                )
            )
        self.blocks = nn.Sequential(*layers)

        self.adjust_residual = None
        if in_dim != out_dim or stride != 1:
            # 用 1 × 1 卷積對齊捷徑和主路徑的形狀，才能逐元素相加。
            self.adjust_residual = nn.Sequential(
                nn.Conv2d(in_dim, out_dim, kernel_size=1, stride=stride, padding=0, bias=False),
                nn.BatchNorm2d(out_dim),
            )

    def forward(self, x):
        residual = x
        if self.adjust_residual:
            residual = self.adjust_residual(x)

        y = self.blocks(x)
        y += residual
        return nn.LeakyReLU(inplace=False)(y)

class CustomCNN(nn.Module):
    def __init__(self, input_shape, num_actions, dueling=False):
        super(CustomCNN, self).__init__()
        # B3：dueling=True 時把輸出拆成狀態價值 V(s) 與動作優勢 A(s,a)，Q = V + A - mean(A)。
        self.dueling = dueling

        # input_shape 只描述單筆輸入 (C, H, W)。A 版的一張灰階影像有 1 個通道。
        channels, _, _ = input_shape

        self.basic = Basic_C2D_Block(channels, 24, k_size=4, stride=4, is_BN=False)   # Basic_C2D_Block
        self.res1  = Res_C2D_Block(24, 48, num_blocks=2, stride=2)                    # Res_C2D_Block
        self.res2  = Res_C2D_Block(48, 96, num_blocks=2, stride=2)                    # Res_C2D_Block

        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)                                # Adaptive Global Average Pooling (自適應全局平均池化)
        self.fc = nn.Linear(96, num_actions)                                          # Fully Connected Layer (全連接層)
        if dueling:
            self.fc_value = nn.Linear(96, 1)                                          # B3：狀態價值 V(s)

    def forward(self, x):
        # 回放記憶體以 uint8 儲存像素。只在這裡除以 255，避免前處理重複正規化。
        x = x.float().div(255.0)
        # 以下標示 A 版各層的輸出形狀，B 代表批次大小。
        x = self.basic(x)  # (B, 24, 22, 22)
        x = self.res1(x)   # (B, 48, 11, 11)
        x = self.res2(x)   # (B, 96, 6, 6)

        # 每個通道取空間平均，保留每筆 96 個特徵。最後一層為每個可選動作輸出一個 Q 值。
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        if self.dueling:
            advantage = self.fc(x)
            return self.fc_value(x) + advantage - advantage.mean(dim=1, keepdim=True)
        return self.fc(x)
