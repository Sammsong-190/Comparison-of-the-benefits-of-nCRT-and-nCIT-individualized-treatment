from __future__ import annotations

import torch
from torch import nn


class ResNet18Backbone(nn.Module):
    """2D ResNet-18 with explicit layer4 access for Grad-CAM."""

    def __init__(self, in_channels: int = 3, pretrained: bool = False, backbone_weights: str | None = None):
        super().__init__()
        try:
            from torchvision.models import ResNet18_Weights, resnet18
        except Exception as exc:
            raise RuntimeError("torchvision is required for the 2.5D ResNet-18 backbone") from exc

        if pretrained and backbone_weights:
            raise ValueError('Choose either torchvision weights or a local ResNet-18 state dict')
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = resnet18(weights=weights)
        if backbone_weights:
            model.load_state_dict(torch.load(backbone_weights, map_location='cpu', weights_only=True), strict=True)
        self.has_initial_weights = pretrained or bool(backbone_weights)
        self.early_stages_frozen = False
        old_conv = model.conv1
        model.conv1 = nn.Conv2d(
            in_channels,
            old_conv.out_channels,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )
        if self.has_initial_weights:
            with torch.no_grad():
                model.conv1.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True).repeat(1, in_channels, 1, 1))

        self.conv1 = model.conv1
        self.bn1 = model.bn1
        self.relu = model.relu
        self.maxpool = model.maxpool
        self.layer1 = model.layer1
        self.layer2 = model.layer2
        self.layer3 = model.layer3
        self.layer4 = model.layer4
        self.avgpool = model.avgpool

    def forward(self, x: torch.Tensor, return_layer4: bool = False):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        layer4_features = self.layer4(x)
        pooled = torch.flatten(self.avgpool(layer4_features), 1)
        if return_layer4:
            return pooled, layer4_features
        return pooled

    def freeze_early_stages(self) -> None:
        if not self.has_initial_weights:
            raise ValueError('Freezing randomly initialized stages is disabled. Supply pretrained weights or train all stages.')
        self.early_stages_frozen = True
        for module in (self.conv1, self.bn1, self.layer1, self.layer2):
            for parameter in module.parameters():
                parameter.requires_grad = False
            module.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.early_stages_frozen:
            for module in (self.conv1, self.bn1, self.layer1, self.layer2):
                module.eval()
        return self


class AttentionMIL(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.v = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Tanh())
        self.u = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Sigmoid())
        self.score = nn.Linear(hidden_dim, 1)

    def forward(self, features: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        attention_logits = self.score(self.v(features) * self.u(features)).squeeze(-1)
        attention_logits = attention_logits.masked_fill(~valid, torch.finfo(attention_logits.dtype).min)
        attention = torch.softmax(attention_logits, dim=1)
        pooled = torch.sum(features * attention.unsqueeze(-1), dim=1)
        return pooled, attention


class PatientModel(nn.Module):
    def __init__(
        self,
        pretrained_backbone: bool = False,
        embedding_dim: int = 256,
        clinical_dim: int | None = None,
        backbone_weights: str | None = None,
    ):
        super().__init__()
        self.backbone = ResNet18Backbone(in_channels=3, pretrained=pretrained_backbone, backbone_weights=backbone_weights)
        self.projection = nn.Sequential(
            nn.Linear(512, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
        )
        self.mil = AttentionMIL(embedding_dim)
        self.supcon_projection = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embedding_dim, 128),
        )
        self.clinical_dim = clinical_dim
        self.clinical_fusion = (
            nn.Sequential(
                nn.Linear(embedding_dim + clinical_dim, embedding_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
            )
            if clinical_dim is not None
            else None
        )
        self.main_head = nn.Linear(embedding_dim, 1)
        self.ypt0_head = nn.Linear(embedding_dim, 1)
        self.ypn0_head = nn.Linear(embedding_dim, 1)

    def freeze_early_stages(self) -> None:
        self.backbone.freeze_early_stages()

    def encode_slices(self, x: torch.Tensor, return_layer4: bool = False):
        if return_layer4:
            features, layer4_features = self.backbone(x, return_layer4=True)
            return self.projection(features), layer4_features
        return self.projection(self.backbone(x))

    def forward(
        self,
        x: torch.Tensor,
        valid: torch.Tensor,
        clinical_features: torch.Tensor | None = None,
        return_layer4: bool = False,
    ) -> dict[str, torch.Tensor]:
        batch, slices = x.shape[:2]
        if valid.shape != (batch, slices) or valid.dtype != torch.bool or not valid.any(dim=1).all():
            raise ValueError('Each patient must have at least one valid slice and a boolean [B, S] mask')
        flat = x[valid].float()
        if return_layer4:
            slice_features, layer4_features = self.encode_slices(flat, return_layer4=True)
        else:
            slice_features = self.encode_slices(flat)
        padded_features = slice_features.new_zeros(batch, slices, slice_features.size(-1))
        padded_features[valid] = slice_features
        pooled, attention = self.mil(padded_features, valid)

        result = {
            "ct_embedding_preclinical": pooled,
            "attention": attention,
            "supcon_projection": self.supcon_projection(pooled),
        }
        head_embedding = pooled
        if clinical_features is not None:
            if self.clinical_fusion is None:
                raise ValueError("clinical_dim must be set when clinical_features are provided")
            if clinical_features.shape[0] != batch or clinical_features.shape[1] != self.clinical_dim:
                raise ValueError(
                    f"clinical_features must have shape [B, {self.clinical_dim}], got {tuple(clinical_features.shape)}"
                )
            head_embedding = self.clinical_fusion(torch.cat([pooled, clinical_features.float()], dim=1))
            result["fused_embedding"] = head_embedding

        result.update(
            {
                "ypT0N0_logit": self.main_head(head_embedding).squeeze(-1),
                "ypT0_logit": self.ypt0_head(head_embedding).squeeze(-1),
                "ypN0_logit": self.ypn0_head(head_embedding).squeeze(-1),
            }
        )
        if return_layer4:
            result["layer4_features"] = layer4_features
            result["layer4_patient_slice_indices"] = valid.nonzero(as_tuple=False)
        return result
