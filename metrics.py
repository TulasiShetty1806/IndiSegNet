import torch

@torch.no_grad()
def confusion_matrix(pred, target, num_classes, ignore_index=255):
    valid = target != ignore_index
    pred, target = pred[valid], target[valid]
    valid2 = (target >= 0) & (target < num_classes)
    pred, target = pred[valid2], target[valid2]
    encoded = target * num_classes + pred
    return torch.bincount(encoded, minlength=num_classes**2).reshape(num_classes, num_classes)

def scores_from_confusion(cm):
    cm = cm.float()
    tp = torch.diag(cm)
    union = cm.sum(0) + cm.sum(1) - tp
    iou = tp / union.clamp_min(1)
    dice = 2 * tp / (cm.sum(0) + cm.sum(1)).clamp_min(1)
    pixel_acc = tp.sum() / cm.sum().clamp_min(1)
    present = union > 0
    return {
        "miou": iou[present].mean().item() if present.any() else 0.0,
        "mean_dice": dice[present].mean().item() if present.any() else 0.0,
        "pixel_accuracy": pixel_acc.item(),
        "class_iou": iou.cpu().tolist(),
        "class_dice": dice.cpu().tolist()
    }
