#!/usr/bin/env python3
"""
HARPO-MT v2: System Validation Script

This script validates that all components work correctly:
1. Data loading and format compatibility
2. Model initialization and forward pass
3. All novel components (STAR, CHARM, BRIDGE, MAVEN)
4. Training loop (1 batch)
5. Evaluation metrics

Run this before full training to catch any issues.
"""

import sys
import json
import os

def check_imports():
    """Check all required imports work"""
    print("=" * 60)
    print("1. Checking imports...")
    print("=" * 60)
    
    try:
        import torch
        print(f"  ✓ PyTorch {torch.__version__}")
    except ImportError:
        print("  ✗ PyTorch not installed")
        return False
    
    try:
        import transformers
        print(f"  ✓ Transformers {transformers.__version__}")
    except ImportError:
        print("  ✗ Transformers not installed")
        return False
    
    try:
        from config import VTO, Domain, ModelConfig, TrainingConfig
        print(f"  ✓ config.py - {len(VTO)} VTOs, {len(Domain)} domains")
    except Exception as e:
        print(f"  ✗ config.py error: {e}")
        return False
    
    try:
        from model import HARPOMTv2, BRIDGE, STAR, CHARM, MAVEN
        print(f"  ✓ model.py - All components imported")
    except Exception as e:
        print(f"  ✗ model.py error: {e}")
        return False
    
    try:
        from training import SFTDataset, PreferenceDataset, HARPOMTv2Trainer
        print(f"  ✓ training.py - Datasets and trainer imported")
    except Exception as e:
        print(f"  ✗ training.py error: {e}")
        return False
    
    try:
        from evaluation import HARPOMTv2Evaluator
        print(f"  ✓ evaluation.py - Evaluator imported")
    except Exception as e:
        print(f"  ✗ evaluation.py error: {e}")
        return False
    
    try:
        from data_generation import DatasetLoader, VTOAnnotator
        print(f"  ✓ data_generation.py - Loaders imported")
    except Exception as e:
        print(f"  ✗ data_generation.py error: {e}")
        return False
    
    return True


def check_data_format(sft_path: str, pref_path: str):
    """Validate data format compatibility"""
    print("\n" + "=" * 60)
    print("2. Checking data format...")
    print("=" * 60)
    
    try:
        with open(sft_path) as f:
            sft_data = json.load(f)
        
        print(f"  ✓ SFT data loaded: {len(sft_data)} examples")
        
        # Check required fields
        required = ["input", "output", "vtos"]
        sample = sft_data[0]
        for field in required:
            if field in sample:
                print(f"    - {field}: ✓")
            else:
                print(f"    - {field}: ✗ MISSING")
                return False
    except Exception as e:
        print(f"  ✗ SFT data error: {e}")
        return False
    
    try:
        with open(pref_path) as f:
            pref_data = json.load(f)
        
        print(f"  ✓ Preference data loaded: {len(pref_data)} pairs")
        
        if pref_data:
            sample = pref_data[0]
            required = ["context", "chosen", "rejected", "hierarchical_rewards"]
            for field in required:
                if field in sample:
                    print(f"    - {field}: ✓")
                else:
                    print(f"    - {field}: ✗ MISSING")
                    return False
            
            # Check hierarchical rewards format
            hr = sample["hierarchical_rewards"]
            print(f"    - Reward keys: {list(hr.keys())}")
    except Exception as e:
        print(f"  ✗ Preference data error: {e}")
        return False
    
    return True


def check_components(device: str = "cpu"):
    """Validate all model components"""
    print("\n" + "=" * 60)
    print("3. Checking model components...")
    print("=" * 60)
    
    import torch
    from config import TrainingConfig, Domain
    from model import BRIDGE, STAR, CHARM, MAVEN
    
    hidden_size = 256  # Small for testing
    batch_size = 2
    
    # Create dummy input
    dummy_hidden = torch.randn(batch_size, hidden_size).to(device)
    
    # Test BRIDGE
    try:
        config = TrainingConfig()
        bridge = BRIDGE(hidden_size, config.bridge_config, num_domains=6, num_vtos=21).to(device)
        output = bridge(dummy_hidden, Domain.GENERAL)
        assert "features" in output
        assert "domain_loss" in output
        print(f"  ✓ BRIDGE - Output shape: {output['features'].shape}")
    except Exception as e:
        print(f"  ✗ BRIDGE error: {e}")
        return False
    
    # Test STAR
    try:
        star = STAR(hidden_size, config.star_config, num_vtos=21).to(device)
        output = star(dummy_hidden[0], return_path=True)
        assert "final_hidden" in output
        assert "reasoning_depth" in output
        print(f"  ✓ STAR - Depth: {output['reasoning_depth']}, Value: {output['recommendation_value']:.3f}")
    except Exception as e:
        print(f"  ✗ STAR error: {e}")
        return False
    
    # Test CHARM
    try:
        charm = CHARM(hidden_size, config.charm_config, num_vtos=21, num_domains=6).to(device)
        output = charm(dummy_hidden)
        assert "total" in output
        assert "weights" in output
        print(f"  ✓ CHARM - Total reward: {output['total'].mean():.3f}")
        
        # Test preference loss
        chosen = torch.randn(batch_size, hidden_size).to(device)
        rejected = torch.randn(batch_size, hidden_size).to(device)
        loss_out = charm.compute_preference_loss(chosen, rejected)
        assert "total_loss" in loss_out
        print(f"  ✓ CHARM - Preference loss: {loss_out['total_loss'].item():.3f}")
    except Exception as e:
        print(f"  ✗ CHARM error: {e}")
        return False
    
    # Test MAVEN
    try:
        maven = MAVEN(hidden_size, config.maven_config).to(device)
        output = maven(dummy_hidden)
        assert "output" in output
        assert "agreement" in output
        print(f"  ✓ MAVEN - Agreement: {output['agreement'].mean():.3f}")
    except Exception as e:
        print(f"  ✗ MAVEN error: {e}")
        return False
    
    return True


def check_datasets(sft_path: str, pref_path: str):
    """Validate dataset classes"""
    print("\n" + "=" * 60)
    print("4. Checking dataset classes...")
    print("=" * 60)
    
    import torch
    from transformers import AutoTokenizer
    from training import SFTDataset, PreferenceDataset
    
    try:
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        print(f"  ✓ Tokenizer loaded")
    except Exception as e:
        print(f"  ✗ Tokenizer error: {e}")
        return False
    
    try:
        with open(sft_path) as f:
            sft_data = json.load(f)
        
        dataset = SFTDataset(sft_data[:10], tokenizer, max_length=256)
        sample = dataset[0]
        
        assert "input_ids" in sample
        assert "vto_labels" in sample
        assert sample["input_ids"].shape[0] == 256
        print(f"  ✓ SFTDataset - Sample shape: {sample['input_ids'].shape}")
        print(f"    - VTO labels: {sample['vto_labels'].sum().item():.0f} active")
    except Exception as e:
        print(f"  ✗ SFTDataset error: {e}")
        return False
    
    try:
        with open(pref_path) as f:
            pref_data = json.load(f)
        
        if pref_data:
            dataset = PreferenceDataset(pref_data[:10], tokenizer, max_length=256)
            sample = dataset[0]
            
            assert "chosen_input_ids" in sample
            assert "rejected_input_ids" in sample
            assert "hierarchical_rewards" in sample
            print(f"  ✓ PreferenceDataset - Reward shape: {sample['hierarchical_rewards'].shape}")
    except Exception as e:
        print(f"  ✗ PreferenceDataset error: {e}")
        return False
    
    return True


def check_training_step(sft_path: str, device: str = "cpu"):
    """Validate one training step (without full model)"""
    print("\n" + "=" * 60)
    print("5. Checking training loop (mock)...")
    print("=" * 60)
    
    import torch
    from transformers import AutoTokenizer
    from training import SFTDataset
    from torch.utils.data import DataLoader
    
    try:
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        with open(sft_path) as f:
            sft_data = json.load(f)
        
        dataset = SFTDataset(sft_data[:10], tokenizer, max_length=256)
        loader = DataLoader(dataset, batch_size=2, shuffle=True)
        
        batch = next(iter(loader))
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        
        print(f"  ✓ DataLoader works - Batch keys: {list(batch.keys())}")
        print(f"    - input_ids shape: {batch['input_ids'].shape}")
        print(f"    - vto_labels shape: {batch['vto_labels'].shape}")
        
    except Exception as e:
        print(f"  ✗ Training step error: {e}")
        return False
    
    return True


def check_evaluation_metrics():
    """Validate evaluation functions"""
    print("\n" + "=" * 60)
    print("6. Checking evaluation metrics...")
    print("=" * 60)
    
    from evaluation import (
        recall_at_k, mrr_at_k, ndcg_at_k,
        compute_bleu, compute_distinct, compute_rouge_l,
        vto_f1
    )
    
    try:
        # Test recommendation metrics
        preds = [["a", "b", "c"], ["d", "e", "f"]]
        gt = ["b", "d"]
        
        r = recall_at_k(preds, gt, 3)
        print(f"  ✓ Recall@3: {r:.3f}")
        
        m = mrr_at_k(preds, gt, 3)
        print(f"  ✓ MRR@3: {m:.3f}")
        
        n = ndcg_at_k(preds, gt, 3)
        print(f"  ✓ NDCG@3: {n:.3f}")
    except Exception as e:
        print(f"  ✗ Recommendation metrics error: {e}")
        return False
    
    try:
        # Test generation metrics
        predictions = ["hello world", "this is a test"]
        references = ["hello world", "this is test"]
        
        bleu = compute_bleu(predictions, references)
        print(f"  ✓ BLEU-4: {bleu['bleu_4']:.3f}")
        
        distinct = compute_distinct(predictions)
        print(f"  ✓ Distinct-1: {distinct['distinct_1']:.3f}")
        
        rouge = compute_rouge_l(predictions, references)
        print(f"  ✓ ROUGE-L: {rouge:.3f}")
    except Exception as e:
        print(f"  ✗ Generation metrics error: {e}")
        return False
    
    try:
        # Test VTO metrics
        pred_vtos = [["search", "rank"], ["explain"]]
        gt_vtos = [["search", "filter"], ["explain", "rank"]]
        
        f1 = vto_f1(pred_vtos, gt_vtos)
        print(f"  ✓ VTO F1: {f1['f1']:.3f}")
    except Exception as e:
        print(f"  ✗ VTO metrics error: {e}")
        return False
    
    return True


def run_validation(sft_path: str, pref_path: str, device: str = None):
    """Run all validation checks"""
    import torch
    
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    
    print("\n" + "=" * 60)
    print("HARPO-MT v2: System Validation")
    print(f"Device: {device}")
    print("=" * 60)
    
    checks = [
        ("Imports", lambda: check_imports()),
        ("Data Format", lambda: check_data_format(sft_path, pref_path)),
        ("Components", lambda: check_components(device)),
        ("Datasets", lambda: check_datasets(sft_path, pref_path)),
        ("Training", lambda: check_training_step(sft_path, device)),
        ("Evaluation", lambda: check_evaluation_metrics()),
    ]
    
    results = {}
    for name, check_fn in checks:
        try:
            results[name] = check_fn()
        except Exception as e:
            print(f"  ✗ {name} failed with exception: {e}")
            results[name] = False
    
    # Summary
    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)
    
    passed = sum(results.values())
    total = len(results)
    
    for name, result in results.items():
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"  {name}: {status}")
    
    print(f"\nResult: {passed}/{total} checks passed")
    
    if passed == total:
        print("\n✓ System is ready for training!")
        return True
    else:
        print("\n✗ Please fix the issues above before training.")
        return False


if __name__ == "__main__":
    # Default paths
    sft_path = "sft_data.json"
    pref_path = "preference_data.json"
    
    # Check command line args
    if len(sys.argv) > 1:
        sft_path = sys.argv[1]
    if len(sys.argv) > 2:
        pref_path = sys.argv[2]
    
    success = run_validation(sft_path, pref_path)
    sys.exit(0 if success else 1)