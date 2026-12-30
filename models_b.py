import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

def freeze_batchnorm(model):
    """BatchNorm katmanlarini egitim sirasinda degerlendirme modunda tut."""
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()

def build_mobilenet(stage, pretrained=True):
    """
    B1: Sadece classifier eğitilir.
    B2: Son üç feature bloğu ve classifier eğitilir.
    B3: Tüm ağ eğitilir.
    """
    if stage not in ["B1", "B2", "B3"]:
        raise ValueError("stage B1, B2 veya B3 olmalıdır.")

    weights = MobileNet_V2_Weights.DEFAULT if pretrained else None  # = IMAGENET1K_V2, as used in training
    model = mobilenet_v2(weights=weights)

    model.classifier[1] = nn.Linear(1280, 43)

    # Önce tüm parametreleri dondur
    for param in model.parameters():
        param.requires_grad = False

    if stage == "B1":
        for param in model.classifier.parameters():
            param.requires_grad = True

    elif stage == "B2":
        for block in model.features[-3:]:
            for param in block.parameters():
                param.requires_grad = True

        for param in model.classifier.parameters():
            param.requires_grad = True

    elif stage == "B3":
        for param in model.parameters():
            param.requires_grad = True

    # BatchNorm katmanlarını tüm aşamalarda dondur
    freeze_batchnorm(model)

    return model
