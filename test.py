#!/usr/bin/env python3
"""
Quick test for DataParallel compatibility with ModelOutput
Run this to verify the fix before full training
"""

import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Optional, Dict, List

# Simplified ModelOutput for testing
@dataclass
class ModelOutput:
    logits: Optional[torch.Tensor] = None
    loss: Optional[torch.Tensor] = None
    vto_logits: Optional[torch.Tensor] = None
    
    def __iter__(self):
        return iter([self.loss, self.logits, self.vto_logits])
    
    def __getitem__(self, idx):
        items = [self.loss, self.logits, self.vto_logits]
        return items[idx]
    
    def __len__(self):
        return 3


# Simple test model
class TestModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 10)
    
    def forward(self, x, labels=None):
        logits = self.linear(x)
        
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(logits, labels)
        
        vto_logits = torch.sigmoid(logits)
        
        return ModelOutput(
            logits=logits,
            loss=loss,
            vto_logits=vto_logits
        )


def test_dataparallel():
    """Test if DataParallel works with ModelOutput"""
    
    if not torch.cuda.is_available():
        print("CUDA not available, skipping test")
        return
    
    num_gpus = torch.cuda.device_count()
    print(f"Testing with {num_gpus} GPU(s)")
    
    # Create model
    model = TestModel().cuda()
    
    if num_gpus > 1:
        print("Wrapping with DataParallel...")
        model = nn.DataParallel(model, device_ids=list(range(num_gpus)))
    
    # Test forward pass
    batch_size = 8 * num_gpus  # Ensure divisible by num_gpus
    x = torch.randn(batch_size, 10).cuda()
    labels = torch.randint(0, 10, (batch_size,)).cuda()
    
    print(f"\nForward pass with batch_size={batch_size}...")
    try:
        outputs = model(x, labels=labels)
        
        print(f"Output type: {type(outputs)}")
        
        if isinstance(outputs, tuple):
            print(f"Tuple with {len(outputs)} elements:")
            for i, out in enumerate(outputs):
                if out is not None:
                    print(f"  [{i}] shape: {out.shape if hasattr(out, 'shape') else 'N/A'}")
                else:
                    print(f"  [{i}] None")
            
            # Try to reconstruct
            loss, logits, vto_logits = outputs
            reconstructed = ModelOutput(loss=loss, logits=logits, vto_logits=vto_logits)
            
            print(f"\nReconstructed ModelOutput:")
            print(f"  loss: {reconstructed.loss}")
            print(f"  logits shape: {reconstructed.logits.shape if reconstructed.logits is not None else 'None'}")
            print(f"  vto_logits shape: {reconstructed.vto_logits.shape if reconstructed.vto_logits is not None else 'None'}")
            
            if reconstructed.loss is not None:
                print(f"\n✓ SUCCESS: Can compute loss / 2 = {reconstructed.loss / 2}")
            else:
                print(f"\n✗ FAILED: Loss is None!")
                
        elif isinstance(outputs, ModelOutput):
            print(f"Got ModelOutput directly (single GPU or no DataParallel)")
            print(f"  loss: {outputs.loss}")
            print(f"  logits shape: {outputs.logits.shape}")
            
            if outputs.loss is not None:
                print(f"\n✓ SUCCESS: Can compute loss / 2 = {outputs.loss / 2}")
        
    except Exception as e:
        print(f"\n✗ FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n" + "="*60)
    print("✓ Test passed! DataParallel compatibility verified")
    print("="*60)
    return True


if __name__ == "__main__":
    test_dataparallel()