"""
Simple Neural Network Model
"""
import torch
import torch.nn as nn
from typing import List


class SimpleNet(nn.Module):
    """Simple feedforward neural network"""
    
    def __init__(
        self,
        input_size: int = 784,
        hidden_sizes: List[int] = [256, 128, 64],
        output_size: int = 10,
        dropout: float = 0.5,
        activation: str = "relu"
    ):
        super(SimpleNet, self).__init__()
        
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.output_size = output_size
        
        # Build layers
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(self._get_activation(activation))
            layers.append(nn.Dropout(dropout))
            prev_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(prev_size, output_size))
        
        self.network = nn.Sequential(*layers)
    
    def _get_activation(self, activation: str):
        """Get activation function"""
        if activation == "relu":
            return nn.ReLU()
        elif activation == "gelu":
            return nn.GELU()
        elif activation == "tanh":
            return nn.Tanh()
        else:
            return nn.ReLU()
    
    def forward(self, x):
        # Flatten input if needed
        if len(x.shape) > 2:
            x = x.view(x.size(0), -1)
        return self.network(x)


class ConvNet(nn.Module):
    """Simple convolutional neural network"""
    
    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 10,
        dropout: float = 0.5
    ):
        super(ConvNet, self).__init__()
        
        self.conv_layers = nn.Sequential(
            # Conv block 1
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            # Conv block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            # Conv block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x


def build_model(cfg):
    """Build model from config"""
    if cfg.model.name == "SimpleNet":
        model = SimpleNet(
            input_size=cfg.model.input_size,
            hidden_sizes=cfg.model.hidden_sizes,
            output_size=cfg.model.output_size,
            dropout=cfg.model.dropout,
            activation=cfg.model.activation
        )
    elif cfg.model.name == "ConvNet":
        model = ConvNet(
            in_channels=cfg.model.get('in_channels', 1),
            num_classes=cfg.model.output_size,
            dropout=cfg.model.dropout
        )
    else:
        raise ValueError(f"Unknown model: {cfg.model.name}")
    
    return model
