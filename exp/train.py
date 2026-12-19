import argparse
import gc
import logging
import platform
import sys
import time
import torch
import torch.nn.functional as F
import torch.nn as nn

# modules for U-Prithvi and Unet
from models.prithvi.u_net import UNet
from models.prithvi.prithvi_segmenter import PritviSegmenter
from models.prithvi.prithvi_unet import PrithviUNet 

import os
from tqdm import tqdm
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter
from enum import Enum
from utils.testing import computeIOU, computeAccuracy, computeMetrics

from utils.customloss import DiceLoss, DiceLoss2 
from segmentation_models_pytorch.losses import FocalLoss, LovaszLoss, JaccardLoss, TverskyLoss
from torch.amp import autocast, GradScaler
 
from data_loading.sen1floods11 import get_loader
import json

import numpy as np
import pandas as pd

import random

DEFAULT_SEEDS = [124, 12, 48, 4, 112]

ATTENTION_BASED_MODELS = ['prithvi', 'prithvi_unet', 'prithvi2.0_300M', 'prithvi2.0_unet_300M', 'prithvi2.0_600M', 'prithvi2.0_unet_600M']

class DatasetType(Enum):
    TRAIN = 'train'
    VALID = 'valid'
    TEST = 'test'
    BOLIVIA = 'bolivia'

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

class SafeLoss(nn.Module):
    def __init__(self, base, ignore_index=255):
        super().__init__()
        self.base = base
        self.ignore_index = ignore_index

    def forward(self, outputs, targets):
        if (targets != self.ignore_index).sum() == 0:
            return outputs.sum() * 0.0  # scalar, keeps the graph, zero gradient
        return self.base(outputs, targets)

def parse_arguments():
    parser = argparse.ArgumentParser(description='Compare Prithvi, UNet, and Prithvi-UNet models')
    parser.add_argument('--data_path', type=str, default='./datasets/sen1floods11_v1.1', help='Path to the data directory.')
    parser.add_argument('--version', type=str, default='RUN1', help='Experiment version')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size for training.')
    parser.add_argument('--torch_seed', type=int, default=124, help='Random seed (overwritten per run by --seeds).')
    parser.add_argument('--seeds', type=int, nargs='+', default=DEFAULT_SEEDS, help='Seeds each model is trained on; metrics are aggregated across them.')

    parser.add_argument('--tv_alpha', type=float, default=0.3, help='Alpha for tversky.')
    parser.add_argument('--tv_beta', type=float, default=0.7, help='Beta for tversky.')
    parser.add_argument('--tv_gamma', type=float, default=1.33, help='Gamma for tversky.')

    parser.add_argument('--model_name', type=str, default=None, help='Model to train.')

    parser.add_argument('--wce_zero', type=float, default=0.7, help='Index zero weight for CE.')
    parser.add_argument('--wce_one', type=float, default=0.3, help='Index one weight for CE.')

    parser.add_argument('--epochs', type=int, default=5, help='Number of training epochs.')
    parser.add_argument('--learning_rate', type=float, default=5e-4, help='Learning rate for the optimizer.')
    parser.add_argument('--loss_func', type=str, default='bce', help='Loss function to use: bce, dice, dice2, focal, lovasz, tversky')
    parser.add_argument('--prithvi_out_channels', type=int, default=768, help='Number of output channels from the Prithvi encoders')
    parser.add_argument('--unet_out_channels', type=int, default=768, help='Number of output channels from the UNet encoders')
    parser.add_argument('--prithvi_finetune_ratio', type=float, default=1, help='Fine-tune ratio for Prithvi models')
    parser.add_argument('--save_model_interval', type=int, default=5, help='Save the model every n epochs')
    parser.add_argument('--test_interval', type=int, default=1, help='Test the model every n epochs')
    parser.add_argument('--combine_func', type=str, default='concat', choices=['concat', 'mul', 'add'], help='Combination function for U-Prithvi')
    parser.add_argument('--random_dropout_prob', type=float, default=2/3, help='Dropout probability for U-Prithvi')

    # Benchmark mode
    parser.add_argument('--bench_mode', action='store_true',
                        help='Run a very short benchmark (1 seed, all models unless --model_name is set) reporting '
                             'inference time per batch, training peak GPU memory and inference peak GPU memory, then save to JSON.')
    parser.add_argument('--bench_warmup', type=int, default=3, help='Warm-up iterations before timing (bench mode).')
    parser.add_argument('--bench_train_steps', type=int, default=10, help='Measured training steps per phase (bench mode).')
    parser.add_argument('--bench_infer_steps', type=int, default=30, help='Measured inference iterations (bench mode).')
    parser.add_argument('--bench_output', type=str, default=None, help='Output JSON path for bench mode (default: ./logs/<version>/BENCH_<timestamp>.json).')

    return parser.parse_args()

def get_number_of_trainable_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_total_parameters(model):
    return sum(p.numel() for p in model.parameters())


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def to_float_dict(d):
    return {k: float(v) for k, v in d.items()}


def aggregate_metrics(list_of_dicts):
    """
    Aggregate a list of flat {metric: value} dicts (one per seed) into
    {metric: {mean, variance, std, per_seed}}.
    Variance is the sample variance (ddof=1) across seeds.
    """
    if not list_of_dicts or any(d is None for d in list_of_dicts):
        return None
    aggregated = {}
    for key in list_of_dicts[0].keys():
        vals = np.array([d[key] for d in list_of_dicts], dtype=float)
        var = float(np.var(vals, ddof=1)) if len(vals) > 1 else 0.0
        aggregated[key] = {
            'mean': float(np.mean(vals)),
            'variance': var,
            'std': float(np.sqrt(var)),
            'per_seed': vals.tolist(),
        }
    return aggregated


def save_features(features, masks, outputs, epoch, batch_idx, model_name, args):
    
    dir = "./logs/"
    os.makedirs(dir, exist_ok=True)
    
    B, _, _, _ = features.shape
 
    features_pooled = torch.mean(features, dim=[2, 3])  # (B, C)
 
    preds = torch.argmax(outputs, dim=1)
   
    records = []
    for i in range(B):
        record = {
            'epoch': epoch,
            'batch': batch_idx,
            'sample_in_batch': i,
            'model': model_name,
            'seed': args.torch_seed,
            'true_label_mean': masks[i].float().mean().item(),   
            'pred_label_mean': preds[i].float().mean().item(),   
            'true_flood_pixels': masks[i].sum().item(),
            'total_pixels': masks[i].numel(),
            'flood_ratio': masks[i].float().mean().item(),
        }
   
        feat_vector = features_pooled[i].detach().cpu().numpy()
        for j, val in enumerate(feat_vector):
            record[f'f_{j:03d}'] = float(val)
        
        records.append(record)
  
    df = pd.DataFrame(records)
 
    filepath = os.path.join(dir, f'{model_name}_FEAT_{args.loss_func}_E{args.epochs}_S{args.torch_seed}.parquet')
    
    if os.path.exists(filepath):
        existing_df = pd.read_parquet(filepath)
        df = pd.concat([existing_df, df], ignore_index=True)
    
    df.to_parquet(filepath, engine='pyarrow', compression='snappy', index=False)

def safe_item(x):
    if torch.is_tensor(x):
        return x.item() if x.numel() == 1 else float('nan')
    return float(x)

def train_model(model, model_name ,loader, optimizer, criterion, epoch, device, args, scaler=None):
    model.train()
     
    batch_losses = []
    batch_accuracies = []
    batch_ious = []
    
    for batch_idx, (imgs, masks) in enumerate(tqdm(loader, desc=f"Training Epoch {epoch+1}"), 0):

        optimizer.zero_grad()
        imgs = imgs.to(device)
        masks = masks.to(device)
         
        with autocast(device_type=str(device).split(':')[0], enabled=scaler is not None, dtype=torch.bfloat16):
            outputs = model(imgs)
    
            targets = masks.squeeze(1)

            if (targets != 255).sum() == 0:
                continue

            loss = criterion(outputs, targets.long())

        if loss.numel() != 1:
            loss = loss.mean() if loss.numel() > 0 else None
        if loss is None or not torch.isfinite(loss):
            logger.warning(f"Skipping batch {batch_idx}: invalid loss")
            optimizer.zero_grad()
            continue
         
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        
        iou = computeIOU(outputs, targets, device)
        accuracy = computeAccuracy(outputs, targets, device)

        batch_losses.append(safe_item(loss))
        batch_accuracies.append(accuracy.cpu().item() if torch.is_tensor(accuracy) else accuracy)
        batch_ious.append(iou.cpu().item() if torch.is_tensor(iou) else iou)
     
    batch_losses = np.array(batch_losses)
    batch_accuracies = np.array(batch_accuracies)
    batch_ious = np.array(batch_ious)

    avg_loss = np.nanmean(batch_losses)
    avg_acc = np.mean(batch_accuracies)
    avg_iou = np.mean(batch_ious)

    std_loss = np.nanstd(batch_losses)
    std_acc = np.std(batch_accuracies)
    std_iou = np.std(batch_ious)
    
    return avg_loss, avg_acc, avg_iou, std_loss, std_acc, std_iou
    
def test(model, loader, criterion, device):
    model.eval()
    metricss = {}
    index = 0
     
    batch_losses = []
    batch_ious_floods = []
    batch_ious_non_floods = []
    batch_accs_floods = []
    batch_accs_non_floods = []
    
    with torch.no_grad():
        for (imgs, masks) in loader:
            imgs = imgs.to(device)
            masks = masks.to(device)

            if (masks.squeeze(1) != 255).sum() == 0:
                continue

            predictions = model(imgs)
            
            metrics = computeMetrics(predictions, masks, device, criterion)
            metricss = {k: metricss.get(k, 0) + v for k, v in metrics.items()}
             
            TP_batch = metrics['TP'].item()
            FP_batch = metrics['FP'].item()
            TN_batch = metrics['TN'].item()
            FN_batch = metrics['FN'].item()
            
            iou_floods_batch = TP_batch / (TP_batch + FN_batch + FP_batch) if (TP_batch + FN_batch + FP_batch) > 0 else 0
            iou_non_floods_batch = TN_batch / (TN_batch + FP_batch + FN_batch) if (TN_batch + FP_batch + FN_batch) > 0 else 0
            acc_floods_batch = TP_batch / (TP_batch + FN_batch) if (TP_batch + FN_batch) > 0 else 0
            acc_non_floods_batch = TN_batch / (TN_batch + FP_batch) if (TN_batch + FP_batch) > 0 else 0
            
            batch_losses.append(metrics['loss'])
            batch_ious_floods.append(iou_floods_batch)
            batch_ious_non_floods.append(iou_non_floods_batch)
            batch_accs_floods.append(acc_floods_batch)
            batch_accs_non_floods.append(acc_non_floods_batch)
            
            index += 1
     
    batch_losses = np.array(batch_losses)
    batch_ious_floods = np.array(batch_ious_floods)
    batch_ious_non_floods = np.array(batch_ious_non_floods)
    batch_accs_floods = np.array(batch_accs_floods)
    batch_accs_non_floods = np.array(batch_accs_non_floods)
     
    TP, FP, TN, FN, loss = metricss['TP'].item(), metricss['FP'].item(), metricss['TN'].item(), metricss['FN'].item(), metricss['loss']
    
    IOU_floods = TP / (TP + FN + FP) if (TP + FN + FP) > 0 else 0
    IOU_non_floods = TN / (TN + FP + FN) if (TN + FP + FN) > 0 else 0
    Avg_IOU = (IOU_floods + IOU_non_floods) / 2

    ACC_floods = TP / (TP + FN) if (TP + FN) > 0 else 0
    ACC_non_floods = TN / (TN + FP) if (TN + FP) > 0 else 0
    Avg_ACC = (ACC_floods + ACC_non_floods) / 2
     
    batch_avg_iou = (batch_ious_floods + batch_ious_non_floods) / 2
    batch_avg_acc = (batch_accs_floods + batch_accs_non_floods) / 2
    
    return {
        'IOU_floods': IOU_floods,
        'IOU_non_floods': IOU_non_floods,
        'Avg_IOU': Avg_IOU,
        'ACC_floods': ACC_floods,
        'ACC_non_floods': ACC_non_floods,
        'Avg_ACC': Avg_ACC,
        'Loss': loss / index,
        'std_Loss': np.std(batch_losses),
        'std_IOU_floods': np.std(batch_ious_floods),
        'std_IOU_non_floods': np.std(batch_ious_non_floods),
        'std_Avg_IOU': np.std(batch_avg_iou),
        'std_ACC_floods': np.std(batch_accs_floods),
        'std_ACC_non_floods': np.std(batch_accs_non_floods),
        'std_Avg_ACC': np.std(batch_avg_acc),
    }


def build_criterion(args, device):
    if args.loss_func == 'diceloss':
        return DiceLoss(device=device)
    if args.loss_func == 'bce':
        return nn.CrossEntropyLoss(weight=torch.tensor([args.wce_zero, args.wce_one], device=device), ignore_index=255)
    if args.loss_func == 'focal':
        return FocalLoss(mode="multiclass", alpha=0.25, gamma=2, ignore_index=255, reduction='mean')
    if args.loss_func == 'lovasz':
        return SafeLoss(LovaszLoss(mode='multiclass', per_image=False, from_logits=True, ignore_index=255))
    if args.loss_func == 'tversky':
        return TverskyLoss(mode='multiclass', alpha=args.tv_alpha, beta=args.tv_beta, gamma=args.tv_gamma, eps=1e-7, ignore_index=255, from_logits=True)
    raise ValueError(f"Unsupported loss function: {args.loss_func}")


def train_single_model(model_name, model, train_loader, valid_loader, test_loader, bolivia_loader, args, device, base_log_dir):
    logger.info(f"\n{'='*80}")
    logger.info(f"Training {model_name} (seed {args.torch_seed})")
    logger.info(f"{'='*80}")
    
    model_log_dir = os.path.join(base_log_dir, model_name)
    os.makedirs(model_log_dir, exist_ok=True)
    model_dir = os.path.join(model_log_dir, 'models')
    os.makedirs(model_dir, exist_ok=True)

    num_params_phase_1 = "N/A"
    num_params_phase_2 = "N/A"
    
    writer = SummaryWriter(model_log_dir)
    
    num_params = get_number_of_trainable_parameters(model)
    num_params_total = get_total_parameters(model)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    criterion = build_criterion(args, device)

    scheduler = torch.optim.lr_scheduler.PolynomialLR(optimizer, args.epochs)
    scaler = GradScaler() if device.type == 'cuda' else None

    attention_based_model = ATTENTION_BASED_MODELS
    
    # Track training metrics for averaging
    phase_1_metrics = {
        'train_losses': [], 'train_accs': [], 'train_ious': [],
        'std_losses': [], 'std_accs': [], 'std_ious': []
    }

    
    if model_name in attention_based_model and args.prithvi_finetune_ratio is not None:
        model.change_prithvi_trainability(False)
        logger.info(f"Prithvi weights frozen. Trainable parameters: {get_number_of_trainable_parameters(model):,}")
        num_params_phase_1 = get_number_of_trainable_parameters(model)
    else:
        pass
    
    # Phase 1
    for epoch in range(args.epochs):
        logger.info(f"\n{model_name} - Epoch {epoch+1}/{args.epochs}")
        num_params_phase_1 = get_number_of_trainable_parameters(model)
        
        if model_name in attention_based_model:
            train_loss, train_acc, train_iou, std_loss, std_acc, std_iou = train_model(model, model_name, train_loader, optimizer, criterion, epoch, device, args, scaler=None)
        else:
            train_loss, train_acc, train_iou, std_loss, std_acc, std_iou = train_model(model, model_name, train_loader, optimizer, criterion, epoch, device, args, scaler=None)
        
        logger.info(f"Train - Loss: {train_loss:.4f} (±{std_loss:.4f}), Accuracy: {train_acc:.4f} (±{std_acc:.4f}), IoU: {train_iou:.4f} (±{std_iou:.4f})")
        
        # Log averages
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Accuracy/train", train_acc, epoch)
        writer.add_scalar("IoU/train", train_iou, epoch)
        
        # Log standard deviations
        writer.add_scalar("Loss_std/train", std_loss, epoch)
        writer.add_scalar("Accuracy_std/train", std_acc, epoch)
        writer.add_scalar("IoU_std/train", std_iou, epoch)
        
        # Collect metrics for phase averaging
        phase_1_metrics['train_losses'].append(train_loss)
        phase_1_metrics['train_accs'].append(train_acc)
        phase_1_metrics['train_ious'].append(train_iou)
        phase_1_metrics['std_losses'].append(std_loss)
        phase_1_metrics['std_accs'].append(std_acc)
        phase_1_metrics['std_ious'].append(std_iou)
        
        scheduler.step()
        
        if (epoch + 1) % args.test_interval == 0:
            val_metrics = test(model, valid_loader, criterion, device)
            logger.info(f"Valid - Avg IOU: {val_metrics['Avg_IOU']:.4f} (±{val_metrics['std_Avg_IOU']:.4f}), "
                       f"Avg ACC: {val_metrics['Avg_ACC']:.4f} (±{val_metrics['std_Avg_ACC']:.4f}), "
                       f"Loss: {val_metrics['Loss']:.4f} (±{val_metrics['std_Loss']:.4f})")
            
            for metric_name, metric_value in val_metrics.items():
                writer.add_scalar(f"{metric_name}/valid", metric_value, epoch)

    # Calculate mean metrics for Phase 1
    phase_1_summary = {
        'mean_train_loss': float(np.mean(phase_1_metrics['train_losses'])),
        'mean_train_acc': float(np.mean(phase_1_metrics['train_accs'])),
        'mean_train_iou': float(np.mean(phase_1_metrics['train_ious'])),
        'mean_std_loss': float(np.mean(phase_1_metrics['std_losses'])),
        'mean_std_acc': float(np.mean(phase_1_metrics['std_accs'])),
        'mean_std_iou': float(np.mean(phase_1_metrics['std_ious']))
    }

    # if finetune ratio is none then it will be end to end FT (Phase 2 will be disabled)

    # Phase 2
    phase_2_summary = None
    if model_name in attention_based_model and args.prithvi_finetune_ratio is not None:
        logger.info(f"\nFine-tuning {model_name}")
        
        # Track training metrics for phase 2 averaging
        phase_2_metrics = {
            'train_losses': [], 'train_accs': [], 'train_ious': [],
            'std_losses': [], 'std_accs': [], 'std_ious': []
        }
        
        finetune_epochs = int(args.epochs * args.prithvi_finetune_ratio)
        model.change_prithvi_trainability(True)
        logger.info(f"Prithvi weights unfrozen. Trainable parameters: {get_number_of_trainable_parameters(model):,}")
        num_params_phase_2 = get_number_of_trainable_parameters(model)
        
        finetune_lr = args.learning_rate * 0.1
        optimizer = torch.optim.AdamW(model.parameters(), lr=finetune_lr)
        scheduler = torch.optim.lr_scheduler.PolynomialLR(optimizer, finetune_epochs)
        
        for epoch in range(args.epochs, args.epochs + finetune_epochs):
            logger.info(f"\n{model_name} - Fine-tune Epoch {epoch+1}/{args.epochs + finetune_epochs}")
             
            train_loss, train_acc, train_iou, std_loss, std_acc, std_iou = train_model(model, model_name, train_loader, optimizer, criterion, epoch, device, args, scaler=None)
            logger.info(f"Train - Loss: {train_loss:.4f} (±{std_loss:.4f}), Accuracy: {train_acc:.4f} (±{std_acc:.4f}), IoU: {train_iou:.4f} (±{std_iou:.4f})")
            
            # Log averages
            writer.add_scalar("Loss/train", train_loss, epoch)
            writer.add_scalar("Accuracy/train", train_acc, epoch)
            writer.add_scalar("IoU/train", train_iou, epoch)
            
            # Log standard deviations
            writer.add_scalar("Loss_std/train", std_loss, epoch)
            writer.add_scalar("Accuracy_std/train", std_acc, epoch)
            writer.add_scalar("IoU_std/train", std_iou, epoch)
            
            # Collect metrics for phase averaging
            phase_2_metrics['train_losses'].append(train_loss)
            phase_2_metrics['train_accs'].append(train_acc)
            phase_2_metrics['train_ious'].append(train_iou)
            phase_2_metrics['std_losses'].append(std_loss)
            phase_2_metrics['std_accs'].append(std_acc)
            phase_2_metrics['std_ious'].append(std_iou)
            
            scheduler.step()
            
            if (epoch + 1) % args.test_interval == 0:
                val_metrics = test(model, valid_loader, criterion, device)
                logger.info(f"Valid - Avg IOU: {val_metrics['Avg_IOU']:.4f} (±{val_metrics['std_Avg_IOU']:.4f}), "
                           f"Avg ACC: {val_metrics['Avg_ACC']:.4f} (±{val_metrics['std_Avg_ACC']:.4f}), "
                           f"Loss: {val_metrics['Loss']:.4f} (±{val_metrics['std_Loss']:.4f})")
                
                for metric_name, metric_value in val_metrics.items():
                    writer.add_scalar(f"{metric_name}/valid", metric_value, epoch)
        
        # Calculate mean metrics for Phase 2
        phase_2_summary = {
            'mean_train_loss': float(np.mean(phase_2_metrics['train_losses'])),
            'mean_train_acc': float(np.mean(phase_2_metrics['train_accs'])),
            'mean_train_iou': float(np.mean(phase_2_metrics['train_ious'])),
            'mean_std_loss': float(np.mean(phase_2_metrics['std_losses'])),
            'mean_std_acc': float(np.mean(phase_2_metrics['std_accs'])),
            'mean_std_iou': float(np.mean(phase_2_metrics['std_ious']))
        }
    
    logger.info(f"\n{model_name} - Final Evaluation")
    
    # Final validation metrics of the finished model (same protocol as test/bolivia)
    valid_metrics = test(model, valid_loader, criterion, device)
    test_metrics = test(model, test_loader, criterion, device)
    bolivia_metrics = test(model, bolivia_loader, criterion, device)
    
    logger.info(f"Valid Set - Avg IOU: {valid_metrics['Avg_IOU']:.4f} (±{valid_metrics['std_Avg_IOU']:.4f}), "
               f"Avg ACC: {valid_metrics['Avg_ACC']:.4f} (±{valid_metrics['std_Avg_ACC']:.4f}), "
               f"Loss: {valid_metrics['Loss']:.4f} (±{valid_metrics['std_Loss']:.4f})")
    logger.info(f"Test Set - Avg IOU: {test_metrics['Avg_IOU']:.4f} (±{test_metrics['std_Avg_IOU']:.4f}), "
               f"Avg ACC: {test_metrics['Avg_ACC']:.4f} (±{test_metrics['std_Avg_ACC']:.4f}), "
               f"Loss: {test_metrics['Loss']:.4f} (±{test_metrics['std_Loss']:.4f})")
    logger.info(f"Bolivia Set - Avg IOU: {bolivia_metrics['Avg_IOU']:.4f} (±{bolivia_metrics['std_Avg_IOU']:.4f}), "
               f"Avg ACC: {bolivia_metrics['Avg_ACC']:.4f} (±{bolivia_metrics['std_Avg_ACC']:.4f}), "
               f"Loss: {bolivia_metrics['Loss']:.4f} (±{bolivia_metrics['std_Loss']:.4f})")
    
    writer.close()
    
    torch.save(model.state_dict(), os.path.join(model_dir, f"model_final.pt"))
    
    return {
        'model_name': model_name,
        'seed': args.torch_seed,
        'num_trainable_params': num_params,
        'num_total_params': num_params_total,
        'params_phase_1': num_params_phase_1,
        'params_phase_2': num_params_phase_2,
        'phase_1_training_summary': phase_1_summary,
        'phase_2_training_summary': phase_2_summary,
        'validation_metrics': to_float_dict(valid_metrics),
        'test_metrics': to_float_dict(test_metrics),
        'bolivia_metrics': to_float_dict(bolivia_metrics)
    }


def build_model(model_name, args, device):
    """Create a freshly initialised model (called once per seed)."""
    if model_name == 'unet':
        return UNet(
            in_channels=args.in_channels, 
            out_channels=args.num_classes, 
            unet_encoder_size=args.unet_out_channels
        )
    if model_name == 'prithvi':
        return PritviSegmenter(
            weights_path='./Prithvi_EO_V1_100M/Prithvi_EO_V1_100M.pt', 
            device=device, 
            output_channels=args.num_classes, 
            prithvi_encoder_size=args.prithvi_out_channels
        )
    if model_name == 'prithvi_unet':
        return PrithviUNet(
            in_channels=args.in_channels, 
            out_channels=args.num_classes, 
            weights_path='./Prithvi_EO_V1_100M/Prithvi_EO_V1_100M.pt', 
            device=device, 
            prithvi_encoder_size=args.prithvi_out_channels, 
            unet_encoder_size=args.unet_out_channels, 
            combine_method=args.combine_func, 
            dropout_prob=args.random_dropout_prob
        )
    raise ValueError(f"Unknown model name: {model_name}")


def aggregate_seed_results(model_name, seed_results, seeds):
    """Combine the per-seed results of one model into a single JSON-ready dict."""
    first = seed_results[0]
    phase_2_available = all(r['phase_2_training_summary'] is not None for r in seed_results)

    return {
        'model_name': model_name,
        'seeds': seeds,
        'num_seeds': len(seeds),
        'variance_type': 'sample variance (ddof=1) across seeds',
        'num_trainable_params': first['num_trainable_params'],
        'num_total_params': first['num_total_params'],
        'params_phase_1': first['params_phase_1'],
        'params_phase_2': first['params_phase_2'],
        'aggregate': {
            'phase_1_training_summary': aggregate_metrics([r['phase_1_training_summary'] for r in seed_results]),
            'phase_2_training_summary': aggregate_metrics([r['phase_2_training_summary'] for r in seed_results]) if phase_2_available else None,
            'validation_metrics': aggregate_metrics([r['validation_metrics'] for r in seed_results]),
            'test_metrics': aggregate_metrics([r['test_metrics'] for r in seed_results]),
            'bolivia_metrics': aggregate_metrics([r['bolivia_metrics'] for r in seed_results]),
        },
        'per_seed': seed_results,
    }


# ----------------------------------------------------------------------------
# Benchmark mode
# ----------------------------------------------------------------------------

MB = 1024 ** 2


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()


def _reset_peak(device):
    """Free cached memory and reset the CUDA peak-memory counter."""
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _peak_mb(device):
    if device.type != 'cuda':
        return None
    torch.cuda.synchronize(device)
    return torch.cuda.max_memory_allocated(device) / MB


def _allocated_mb(device):
    if device.type != 'cuda':
        return None
    torch.cuda.synchronize(device)
    return torch.cuda.memory_allocated(device) / MB


def _time_stats_ms(times_s):
    arr = np.array(times_s, dtype=float) * 1000.0
    return {
        'mean': float(arr.mean()),
        'std': float(arr.std()),
        'median': float(np.median(arr)),
        'min': float(arr.min()),
        'max': float(arr.max()),
    }


def collect_bench_batches(loader, n_batches):
    """Grab up to n_batches (imgs, masks) from the loader on CPU, skipping all-ignored masks."""
    batches = []
    for imgs, masks in loader:
        if (masks.squeeze(1) != 255).sum() == 0:
            continue
        batches.append((imgs, masks))
        if len(batches) >= n_batches:
            break
    if not batches:
        raise RuntimeError("Could not collect any valid batch for benchmarking.")
    return batches


def benchmark_inference(model, imgs_cpu, device, warmup, iters):
    """Time forward passes and record peak GPU memory (weights + activations) in eval mode / no_grad."""
    model.eval()
    model.zero_grad(set_to_none=True)
    imgs = imgs_cpu.to(device)

    _reset_peak(device)
    weights_mb = _allocated_mb(device)

    times = []
    with torch.no_grad():
        for _ in range(warmup):
            model(imgs)
        _sync(device)
        for _ in range(iters):
            _sync(device)
            t0 = time.perf_counter()
            model(imgs)
            _sync(device)
            times.append(time.perf_counter() - t0)

    peak = _peak_mb(device)
    stats = _time_stats_ms(times)
    del imgs
    return {
        'batch_size': int(imgs_cpu.shape[0]),
        'warmup_iters': warmup,
        'timed_iters': iters,
        'inference_time_per_batch_ms': stats,
        'inference_time_per_sample_ms_mean': stats['mean'] / imgs_cpu.shape[0],
        'inference_peak_gpu_mem_mb': peak,
        'allocated_before_inference_mb': weights_mb,
    }


def benchmark_training(model, criterion, batches, device, lr, warmup, steps):
    """Run a few optimisation steps; record peak GPU memory (weights + grads + optimizer state + activations)."""
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    optimizer.zero_grad(set_to_none=True)

    _reset_peak(device)
    allocated_before = _allocated_mb(device)

    times = []
    for i in range(warmup + steps):
        imgs, masks = batches[i % len(batches)]
        imgs = imgs.to(device)
        masks = masks.to(device)

        _sync(device)
        t0 = time.perf_counter()
        optimizer.zero_grad()
        outputs = model(imgs)
        targets = masks.squeeze(1)
        loss = criterion(outputs, targets.long())
        if loss.numel() != 1:
            loss = loss.mean()
        loss.backward()
        optimizer.step()
        _sync(device)
        if i >= warmup:
            times.append(time.perf_counter() - t0)

    peak = _peak_mb(device)

    # Release grads / optimizer state so the next measurement starts clean
    optimizer.zero_grad(set_to_none=True)
    del optimizer, outputs, loss, imgs, masks
    _reset_peak(device)

    return {
        'trainable_params': get_number_of_trainable_parameters(model),
        'learning_rate': lr,
        'warmup_steps': warmup,
        'timed_steps': steps,
        'train_step_time_ms': _time_stats_ms(times),
        'train_peak_gpu_mem_mb': peak,
        'allocated_before_training_mb': allocated_before,
    }


def run_benchmark(args, device, model_names):
    seed = list(args.seeds)[0]
    args.torch_seed = seed
    criterion = build_criterion(args, device)

    logger.info(f"Bench mode: seed={seed}, models={model_names}, batch_size={args.batch_size}")
    if device.type != 'cuda':
        logger.warning(f"Device is '{device.type}': GPU peak-memory numbers are only available on CUDA (reported as null).")

    # Only the train split is needed: one fixed batch for inference + a few batches for training steps.
    set_seed(seed)
    train_loader = get_loader(args.data_path, DatasetType.TRAIN.value, args)
    n_needed = max(1, min(args.bench_warmup + args.bench_train_steps, 8))
    batches = collect_bench_batches(train_loader, n_needed)
    inference_batch = batches[0][0]

    results = {}
    for model_name in model_names:
        logger.info(f"\n{'#'*80}\nBenchmarking {model_name}\n{'#'*80}")
        entry = {'model_name': model_name}
        model = None
        try:
            set_seed(seed)
            _reset_peak(device)
            model = build_model(model_name, args, device).to(device)
            entry['num_total_params'] = get_total_parameters(model)

            # 1) Inference first, on a fresh model (no grads / optimizer state resident)
            entry['inference'] = benchmark_inference(
                model, inference_batch, device, args.bench_warmup, args.bench_infer_steps)
            logger.info(f"{model_name} inference: "
                        f"{entry['inference']['inference_time_per_batch_ms']['mean']:.2f} ms/batch, "
                        f"peak mem {entry['inference']['inference_peak_gpu_mem_mb']} MB")

            # 2) Training. Frozen-encoder warm-up phase and fine-tune phase mirror train_single_model.
            two_phase = model_name in ATTENTION_BASED_MODELS and args.prithvi_finetune_ratio is not None
            if two_phase:
                phases = [('phase_1_frozen_prithvi', False, args.learning_rate),
                          ('phase_2_finetune_prithvi', True, args.learning_rate * 0.1)]
            else:
                phases = [('end_to_end', None, args.learning_rate)]

            train_phases = {}
            for phase_name, prithvi_trainable, lr in phases:
                if prithvi_trainable is not None:
                    model.change_prithvi_trainability(prithvi_trainable)
                train_phases[phase_name] = benchmark_training(
                    model, criterion, batches, device, lr, args.bench_warmup, args.bench_train_steps)
                logger.info(f"{model_name} train [{phase_name}]: "
                            f"peak mem {train_phases[phase_name]['train_peak_gpu_mem_mb']} MB, "
                            f"{train_phases[phase_name]['train_step_time_ms']['mean']:.2f} ms/step")

            peaks = [p['train_peak_gpu_mem_mb'] for p in train_phases.values() if p['train_peak_gpu_mem_mb'] is not None]
            entry['training'] = {
                'train_peak_gpu_mem_mb': max(peaks) if peaks else None,  # max over phases
                'phases': train_phases,
            }
            entry['error'] = None
        except torch.cuda.OutOfMemoryError as e:
            logger.error(f"{model_name}: CUDA OOM during benchmark")
            entry['error'] = f"CUDA OOM: {e}"
        except Exception as e:  # keep going with the remaining models
            logger.exception(f"{model_name}: benchmark failed")
            entry['error'] = f"{type(e).__name__}: {e}"
        finally:
            del model
            _reset_peak(device)

        results[model_name] = entry

    meta = {
        'timestamp': datetime.now().isoformat(timespec='seconds'),
        'seed': seed,
        'batch_size': args.batch_size,
        'loss_func': args.loss_func,
        'device': str(device),
        'gpu_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'torch_version': torch.__version__,
        'python_version': platform.python_version(),
        'warmup_iters': args.bench_warmup,
        'train_steps': args.bench_train_steps,
        'infer_steps': args.bench_infer_steps,
        'precision': 'fp32 (autocast disabled, same as training loop)',
        'notes': {
            'memory': 'torch.cuda.max_memory_allocated (MB, 1 MB = 2^20 bytes); includes model weights. Excludes the CUDA context and allocator cache.',
            'inference': 'eval mode, torch.no_grad, fixed batch, synchronized timing; run before training on a freshly built model.',
            'training': 'forward + loss + backward + AdamW step; train_peak_gpu_mem_mb is the max over phases.',
        },
    }
    return {'meta': meta, 'results': results}


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device('mps') if torch.backends.mps.is_available() else device
    logger.info(f'Using device: {device}')

    seeds = list(args.seeds)
    seeds_tag = '-'.join(str(s) for s in seeds)

    args.num_classes = 2
    args.in_channels = 6

    if args.prithvi_finetune_ratio == 0:
        args.prithvi_finetune_ratio = None

    all_model_names = ['unet', 'prithvi', 'prithvi_unet']
    model_names = all_model_names if args.model_name is None else [args.model_name]

    if args.bench_mode:
        bench = run_benchmark(args, device, model_names)
        if args.bench_output:
            bench_file = args.bench_output
        else:
            bench_dir = os.path.join('.', 'logs', args.version)
            bench_file = os.path.join(bench_dir, f"BENCH_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        os.makedirs(os.path.dirname(os.path.abspath(bench_file)), exist_ok=True)
        with open(bench_file, 'w') as f:
            json.dump(bench, f, indent=4, default=float)
        logger.info(f"\nBenchmark results saved to: {bench_file}")
        return

    if args.loss_func == "tversky":
        base_log_dir = f'./logs/{args.version}/Bolivia_{args.epochs}E_{args.loss_func.upper()}_A{args.tv_alpha}_B{args.tv_beta}_G{args.tv_gamma}_E{args.epochs}_seeds_{seeds_tag}'
    elif args.loss_func == "bce":
        base_log_dir = f'./logs/{args.version}/Bolivia_{args.epochs}E_{args.loss_func.upper()}_Z{args.wce_zero}_O{args.wce_one}_E{args.epochs}_seeds_{seeds_tag}'
    else:
        base_log_dir = f'./logs/{args.version}/Bolivia_{args.epochs}E_{args.loss_func.upper()}_{args.version}_seeds_{seeds_tag}'

    os.makedirs(base_log_dir, exist_ok=True)

    logger.info(f"Model/s to be trained: {model_names}")
    logger.info(f"Seeds: {seeds}")

    results = []
    for model_name in model_names:
        seed_results = []

        for seed in seeds:
            logger.info(f"\n{'#'*80}\n{model_name} - SEED {seed}\n{'#'*80}")

            # Everything seed-dependent is (re)created per seed:
            # RNG state, data loaders (shuffling) and model initialisation.
            args.torch_seed = seed
            set_seed(seed)

            logger.info("Loading datasets...")
            train_loader = get_loader(args.data_path, DatasetType.TRAIN.value, args)
            valid_loader = get_loader(args.data_path, DatasetType.VALID.value, args)
            test_loader = get_loader(args.data_path, DatasetType.TEST.value, args)
            bolivia_loader = get_loader(args.data_path, DatasetType.BOLIVIA.value, args)

            model = build_model(model_name, args, device).to(device)

            seed_log_dir = os.path.join(base_log_dir, f'seed_{seed}')
            os.makedirs(seed_log_dir, exist_ok=True)

            result = train_single_model(
                model_name, model, train_loader, valid_loader, test_loader, bolivia_loader,
                args, device, seed_log_dir
            )
            seed_results.append(result)

            del model
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

        aggregated = aggregate_seed_results(model_name, seed_results, seeds)
        results.append(aggregated)

        for split in ['validation_metrics', 'test_metrics', 'bolivia_metrics']:
            agg = aggregated['aggregate'][split]
            logger.info(f"{model_name} [{split}] Avg_IOU: {agg['Avg_IOU']['mean']:.4f} "
                        f"(var {agg['Avg_IOU']['variance']:.6f}), "
                        f"Avg_ACC: {agg['Avg_ACC']['mean']:.4f} (var {agg['Avg_ACC']['variance']:.6f})")
    
    if args.loss_func == "tversky":
        results_file = os.path.join(base_log_dir, f'{args.loss_func.upper()}_A{args.tv_alpha}_B{args.tv_beta}_G{args.tv_gamma}_E{args.epochs}_seeds_{seeds_tag}.json')
    elif args.loss_func == "bce":
        results_file = os.path.join(base_log_dir, f'{args.loss_func.upper()}_Z{args.wce_zero}_O{args.wce_one}_E{args.epochs}_seeds_{seeds_tag}.json')
    else:
        results_file = os.path.join(base_log_dir, f'{args.loss_func.upper()}_e{args.epochs}_seeds_{seeds_tag}.json')

    with open(results_file, 'w') as f:
        json.dump(results, f, indent=4, default=float)
    logger.info(f"\nResults saved to: {results_file}")
    

if __name__ == '__main__':
    args = parse_arguments()
    main(args)