import torch
import yaml
import sys
import traceback
from src.models.dams_gct import build_dams_gct
from src.training.losses import CombinedLoss, EvidentialClassificationLoss
from src.training.losses import FocalLoss
import torch.nn as nn

try:
    with open("configs/hpc_multiphysio_hrc.yaml") as f:
        config = yaml.safe_load(f)

    model = build_dams_gct(config)
    model.train()

    # Mock batch like multiphysio
    batch_size = 64
    dummy_features = torch.randn(batch_size, 12, 5)  # The exact shape passed for fallback!
    dummy_labels = torch.randint(0, 2, (batch_size,))

    unc_loss = EvidentialClassificationLoss(num_classes=2, lambda_kl=0.1)
    task_loss = FocalLoss()
    criterion = CombinedLoss(task_loss, unc_loss)

    outputs = model(dummy_features)
    loss_dict = criterion(outputs, dummy_labels, epoch=0)
    loss = loss_dict["total_loss"]
    
    print("Outputs requires_grad:", {k: v.requires_grad for k, v in outputs.items() if isinstance(v, torch.Tensor)})
    print("Loss value:", loss.item())
    print("Loss requires_grad:", loss.requires_grad)

    loss.backward()
    
    has_grads = False
    for name, param in model.named_parameters():
        if param.grad is not None:
            has_grads = True
            break
    print("Model has gradients:", has_grads)

    print("Backward successful!")
except Exception as e:
    traceback.print_exc()
    sys.exit(1)
