"""
Main training script
"""
import os
import hydra
from omegaconf import DictConfig, OmegaConf
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import wandb

from models import build_model
from data import get_dataloaders
from utils import (
    set_seed, get_device, save_checkpoint, load_checkpoint,
    AverageMeter, accuracy
)


def train_epoch(model, train_loader, criterion, optimizer, device, cfg):
    """Train for one epoch"""
    model.train()
    
    losses = AverageMeter()
    top1 = AverageMeter()
    
    pbar = tqdm(train_loader, desc="Training")
    for batch_idx, (data, target) in enumerate(pbar):
        data, target = data.to(device), target.to(device)
        
        # Forward pass
        output = model(data)
        loss = criterion(output, target)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        if cfg.training.gradient_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 
                cfg.training.gradient_clip
            )
        
        optimizer.step()
        
        # Measure accuracy and record loss
        acc1 = accuracy(output, target, topk=(1,))[0]
        losses.update(loss.item(), data.size(0))
        top1.update(acc1.item(), data.size(0))
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{losses.avg:.4f}',
            'acc': f'{top1.avg:.2f}%'
        })
    
    return losses.avg, top1.avg


def validate(model, val_loader, criterion, device):
    """Validate model"""
    model.eval()
    
    losses = AverageMeter()
    top1 = AverageMeter()
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Validation")
        for data, target in pbar:
            data, target = data.to(device), target.to(device)
            
            # Forward pass
            output = model(data)
            loss = criterion(output, target)
            
            # Measure accuracy and record loss
            acc1 = accuracy(output, target, topk=(1,))[0]
            losses.update(loss.item(), data.size(0))
            top1.update(acc1.item(), data.size(0))
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{losses.avg:.4f}',
                'acc': f'{top1.avg:.2f}%'
            })
    
    return losses.avg, top1.avg


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig):
    """Main training function"""
    
    # Print config
    print("=" * 80)
    print("Configuration:")
    print(OmegaConf.to_yaml(cfg))
    print("=" * 80)
    
    # Set seed for reproducibility
    set_seed(cfg.experiment.seed)
    
    # Get device
    device = get_device(cfg.training.device)
    
    # Initialize wandb
    if cfg.logging.wandb.enabled:
        wandb.init(
            project=cfg.logging.wandb.project,
            entity=cfg.logging.wandb.entity,
            name=cfg.experiment.name,
            config=OmegaConf.to_container(cfg, resolve=True)
        )
    
    # Build model
    print("\nBuilding model...")
    model = build_model(cfg)
    model = model.to(device)
    print(f"Model: {cfg.model.name}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Get data loaders
    print("\nLoading data...")
    train_loader, val_loader, test_loader = get_dataloaders(cfg)
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    
    # Define loss function
    criterion = nn.CrossEntropyLoss()
    
    # Define optimizer
    if cfg.optimizer.name == "Adam":
        optimizer = optim.Adam(
            model.parameters(),
            lr=cfg.optimizer.learning_rate,
            weight_decay=cfg.optimizer.weight_decay,
            betas=cfg.optimizer.betas
        )
    elif cfg.optimizer.name == "SGD":
        optimizer = optim.SGD(
            model.parameters(),
            lr=cfg.optimizer.learning_rate,
            momentum=0.9,
            weight_decay=cfg.optimizer.weight_decay
        )
    else:
        raise ValueError(f"Unknown optimizer: {cfg.optimizer.name}")
    
    # Define scheduler
    if cfg.scheduler.name == "CosineAnnealingLR":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=cfg.scheduler.T_max,
            eta_min=cfg.scheduler.eta_min
        )
    elif cfg.scheduler.name == "StepLR":
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=30,
            gamma=0.1
        )
    else:
        scheduler = None
    
    # Resume from checkpoint if specified
    start_epoch = 0
    best_val_loss = float('inf')
    if cfg.checkpoint.resume:
        start_epoch, best_val_loss = load_checkpoint(
            model, optimizer, cfg.checkpoint.resume
        )
    
    # Training loop
    print("\nStarting training...")
    for epoch in range(start_epoch, cfg.training.epochs):
        print(f"\nEpoch {epoch+1}/{cfg.training.epochs}")
        print("-" * 80)
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, cfg
        )
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # Update scheduler
        if scheduler is not None:
            scheduler.step()
        
        # Log metrics
        lr = optimizer.param_groups[0]['lr']
        print(f"\nTrain Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        print(f"Learning Rate: {lr:.6f}")
        
        if cfg.logging.wandb.enabled:
            wandb.log({
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'train_acc': train_acc,
                'val_loss': val_loss,
                'val_acc': val_acc,
                'lr': lr
            })
        
        # Save checkpoint
        if (epoch + 1) % cfg.logging.save_interval == 0:
            checkpoint_path = os.path.join(
                cfg.checkpoint.save_dir,
                f"{cfg.experiment.name}_epoch_{epoch+1}.pth"
            )
            save_checkpoint(model, optimizer, epoch + 1, val_loss, checkpoint_path)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_checkpoint_path = os.path.join(
                cfg.checkpoint.save_dir,
                f"{cfg.experiment.name}_best.pth"
            )
            save_checkpoint(model, optimizer, epoch + 1, val_loss, best_checkpoint_path)
            print(f"New best model saved! Val Loss: {val_loss:.4f}")
    
    # Test
    print("\n" + "=" * 80)
    print("Testing best model...")
    if os.path.exists(best_checkpoint_path):
        load_checkpoint(model, optimizer, best_checkpoint_path)
    
    test_loss, test_acc = validate(model, test_loader, criterion, device)
    print(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%")
    
    if cfg.logging.wandb.enabled:
        wandb.log({
            'test_loss': test_loss,
            'test_acc': test_acc
        })
        wandb.finish()
    
    print("=" * 80)
    print("Training completed!")


if __name__ == "__main__":
    main()
