"""
Data loading utilities
"""
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import os


def get_data_transforms(augmentation=False):
    """Get data transforms for training and validation"""
    
    if augmentation:
        train_transform = transforms.Compose([
            transforms.RandomRotation(10),
            transforms.RandomAffine(0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
    else:
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
    
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    return train_transform, val_transform


def get_mnist_loaders(cfg):
    """Get MNIST data loaders"""
    
    # Create data directory
    os.makedirs(cfg.data.data_dir, exist_ok=True)
    
    # Get transforms
    train_transform, val_transform = get_data_transforms(
        cfg.data.get('augmentation', False)
    )
    
    # Load datasets
    train_dataset = datasets.MNIST(
        root=cfg.data.data_dir,
        train=True,
        download=True,
        transform=train_transform
    )
    
    test_dataset = datasets.MNIST(
        root=cfg.data.data_dir,
        train=False,
        download=True,
        transform=val_transform
    )
    
    # Split train into train and validation
    train_size = int(cfg.data.train_split * len(train_dataset))
    val_size = len(train_dataset) - train_size
    
    train_dataset, val_dataset = random_split(
        train_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(cfg.experiment.seed)
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=cfg.data.shuffle,
        num_workers=cfg.training.num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.training.num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.training.num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


def get_dataloaders(cfg):
    """Get data loaders based on config"""
    
    if cfg.data.name == "MNIST":
        return get_mnist_loaders(cfg)
    else:
        raise ValueError(f"Unknown dataset: {cfg.data.name}")
