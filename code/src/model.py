import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

class TumorNet(nn.Module):
    def __init__ (self):
        super().__init__()

        efficient_net = timm.create_model('efficientnet_b0', pretrained=True)

        self.conv_layers = nn.Sequential(*list(efficient_net.children())[:-2])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(1280, 4)
        )

        self.loss_criterion = nn.CrossEntropyLoss(reduction='mean')

        for param in self.conv_layers.parameters():
            param.requires_grad = False
        
    def forward(self, x):
        x = self.conv_layers(x)
        x = self.avgpool(x)
        x = self.fc_layers(x)
        return x

    def compute_loss(self, outputs, targets):
        return self.loss_criterion(outputs, targets)

class TumorNetOptimized(nn.Module):
    def __init__(self, num_classes=4, pretrained=True, hidden_dim=512, dropout=0.4):
        super().__init__()
        # pretrained model as feature extractor (no classifier, global pooled)
        self.pretrained_model = timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=0, global_pool='avg')
        # We know the backbone is EfficientNet-B0, use its known output size (1280)
        in_features = 1280 
        self.fc_layers = nn.Sequential(
            nn.Linear(in_features, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )

        # loss: try label smoothing if available, otherwise plain CE
        try:
            self.loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
        except TypeError:
            self.loss_fn = nn.CrossEntropyLoss()

        # freeze pretrained model by default (train head first)
        for p in self.pretrained_model.parameters():
            p.requires_grad = False

        # initialize head (fc_layers) weights (simple, small-scope init)
        nn.init.kaiming_normal_(self.fc_layers[0].weight, nonlinearity='linear')
        nn.init.normal_(self.fc_layers[-1].weight, 0, 0.01)
        nn.init.zeros_(self.fc_layers[-1].bias)

    def forward(self, x):
        # EfficientNet-B0 created with num_classes=0 and global_pool='avg'
        # returns a 2-D feature vector of shape (B, 1280). We assume that here
        # (no need for extra shape checks since we target EfficientNet-B0 only).
        features = self.pretrained_model(x)
        return self.fc_layers(features)

    def compute_loss(self, outputs, targets):
        return self.loss_fn(outputs, targets)

    def unfreeze_pretrained_model(self):
        for p in self.pretrained_model.parameters():
            p.requires_grad = True

class TumorViT(nn.Module):
    def __init__(self, 
                 model_name="vit_base_patch16_224",
                 num_classes=4,
                 hidden_dim=256, 
                 pretrained=True, 
                 dropout=0.0, 
                 attn_dropout=0.0):
        super().__init__()

        # Load pre-trained Vision Transformer model
        self.vit_model = timm.create_model(model_name, 
                                          pretrained=pretrained, 
                                          num_classes=num_classes,
                                          drop_rate=dropout,
                                          attn_drop_rate=attn_dropout)
        
        # Replace classifier head
        in_features = 768
        self.vit_model.head = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_classes)
        )

        # Freeze first 8 transformer layers to retain pre-trained features
        for name, param in self.vit_model.named_parameters():
            if "blocks." in name and int(name.split("blocks.")[1].split(".")[0]) < 8:
                param.requires_grad = False

        # Define loss function
        self.loss_criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    def forward(self, x):
        return self.vit_model(x)
    def compute_loss(self, outputs, targets):
        return self.loss_criterion(outputs, targets)
    


class TumorResNet(nn.Module):
    def __init__(
        self,
        backbone: str = "resnet18",
        num_classes: int = 4,
        pretrained: bool = True,
        hidden_dim: int = 512,
        dropout: float = 0.3,
        freeze_backbone: bool = True,
    ):
        super().__init__()

        self.backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
        )

        in_features = getattr(self.backbone, "num_features", None)
        if in_features is None:
            in_features = 512

        self.head = nn.Sequential(
            nn.Linear(in_features, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

        try:
            self.loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
        except TypeError:
            self.loss_fn = nn.CrossEntropyLoss()

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        nn.init.kaiming_normal_(self.head[0].weight, nonlinearity="linear")
        nn.init.normal_(self.head[-1].weight, 0, 0.01)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        feats = self.backbone(x)
        return self.head(feats)

    def compute_loss(self, outputs, targets):
        return self.loss_fn(outputs, targets)

    def unfreeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = True

