#!/usr/bin/env python3
"""
HARPO-MT v2: Run Training with Your Prepared Data

This script is specifically designed to work with your pre-prepared data:
- sft_data.json (1500 examples)
- preference_data.json (450 pairs)

Usage:
    python run_training.py --sft sft_data.json --pref preference_data.json
"""

import argparse
import json
import os
import sys
from datetime import datetime


def main():
    parser = argparse.ArgumentParser(description="Run HARPO-MT v2 Training")
    parser.add_argument("--sft", default="sft_data.json", help="SFT data path")
    parser.add_argument("--pref", default="preference_data.json", help="Preference data path")
    parser.add_argument("--output", default="./harpo_7B_output", help="Output directory")
    parser.add_argument("--device", default=None, help="Device (auto-detect if not set)")
    parser.add_argument("--epochs", type=int, default=2, help="Epochs per stage")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size")
    parser.add_argument("--test-split", type=float, default=0.1, help="Test split ratio")
    parser.add_argument("--skip-stages", nargs="*", default=[], 
                        help="Stages to skip: sft, charm, star, maven")
    parser.add_argument("--validate-only", action="store_true", help="Only validate data")
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("HARPO-MT v2: Hierarchical Agentic Reasoning with Preference Optimization")
    print("=" * 70)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Step 1: Validate data
    print("\n[Step 1/4] Validating your data...")
    
    if not validate_data(args.sft, args.pref):
        print("❌ Data validation failed. Please check your data format.")
        sys.exit(1)
    
    if args.validate_only:
        print("\n✓ Validation complete!")
        sys.exit(0)
    
    # Step 2: Setup
    print("\n[Step 2/4] Setting up training...")
    
    import torch
    from config import TrainingConfig, ModelConfig
    
    # Auto-detect device
    device = args.device
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
            print(f"  Using CUDA: {torch.cuda.get_device_name(0)}")
        elif torch.backends.mps.is_available():
            device = "mps"
            print("  Using Apple MPS")
        else:
            device = "cpu"
            print("  Using CPU (training will be slow)")
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Step 3: Load data
    print("\n[Step 3/4] Loading data...")
    
    with open(args.sft) as f:
        sft_data = json.load(f)
    
    with open(args.pref) as f:
        pref_data = json.load(f)
    
    # Split data
    n_sft = len(sft_data)
    n_pref = len(pref_data)
    
    test_size_sft = int(n_sft * args.test_split)
    test_size_pref = int(n_pref * args.test_split)
    
    train_sft = sft_data[:-test_size_sft] if test_size_sft > 0 else sft_data
    test_sft = sft_data[-test_size_sft:] if test_size_sft > 0 else []
    
    train_pref = pref_data[:-test_size_pref] if test_size_pref > 0 else pref_data
    test_pref = pref_data[-test_size_pref:] if test_size_pref > 0 else []
    
    print(f"  SFT: {len(train_sft)} train, {len(test_sft)} test")
    print(f"  Preference: {len(train_pref)} train, {len(test_pref)} test")
    
    # Save splits
    with open(os.path.join(args.output, "train_sft.json"), "w") as f:
        json.dump(train_sft, f)
    with open(os.path.join(args.output, "test_sft.json"), "w") as f:
        json.dump(test_sft, f)
    with open(os.path.join(args.output, "train_pref.json"), "w") as f:
        json.dump(train_pref, f)
    with open(os.path.join(args.output, "test_pref.json"), "w") as f:
        json.dump(test_pref, f)
    
    # Step 4: Train
    print("\n[Step 4/4] Starting training...")
    
    from training import run_full_training
    
    # Try to use GPU config for optimal settings
    gpu_config = None
    try:
        from gpu_config import detect_gpu_config
        gpu_config = detect_gpu_config()
    except ImportError:
        print("Note: gpu_config.py not found, using default settings")
    
    model, trainer = run_full_training(
        sft_data_path=os.path.join(args.output, "train_sft.json"),
        preference_data_path=os.path.join(args.output, "train_pref.json"),
        model_name="Qwen/Qwen2.5-0.5B-Instruct",  # FIXED: Use Qwen-7B-Instruct
        output_dir=args.output,
        device=device,
        skip_stages=args.skip_stages,
        gpu_config=gpu_config
    )
    
    # Get the actual model (unwrap DataParallel if needed)
    actual_model = model
    if hasattr(model, 'module'):
        actual_model = model.module
    
    # Step 5: Evaluate
    print("\n[Step 5] Final Evaluation...")
    
    from evaluation import HARPOMTv2Evaluator
    
    # Create cache dir for evaluation results
    eval_cache_dir = os.path.join(args.output, "eval_cache")
    os.makedirs(eval_cache_dir, exist_ok=True)
    
    # Use the unwrapped model for evaluation
    evaluator = HARPOMTv2Evaluator(actual_model, device)
    results = evaluator.run_full_evaluation(
        test_sft, test_pref, 
        max_samples=50,
        cache_dir=eval_cache_dir  # Pass cache dir for detailed results
    )
    
    # Save results with custom serializer to handle enums
    results_path = os.path.join(args.output, "evaluation_results.json")
    
    def serialize_for_json(obj):
        """Custom serializer that handles enums and other non-JSON types"""
        if hasattr(obj, 'value'):  # Handle Enum
            return obj.value
        elif hasattr(obj, '__dict__'):
            return {k: serialize_for_json(v) for k, v in obj.__dict__.items()}
        elif isinstance(obj, dict):
            return {k: serialize_for_json(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [serialize_for_json(item) for item in obj]
        else:
            return obj
    
    from dataclasses import asdict
    with open(results_path, "w") as f:
        json.dump(serialize_for_json(asdict(results)), f, indent=2)
    
    print(f"\n{'='*70}")
    print("TRAINING COMPLETE!")
    print(f"{'='*70}")
    print(f"Output directory: {args.output}")
    print(f"Checkpoints: {args.output}/checkpoints/")
    print(f"Results: {results_path}")
    print(f"Detailed evaluation results: {eval_cache_dir}")
    print(f"\nTo chat: python main.py chat --checkpoint {args.output}/checkpoints/final")


def validate_data(sft_path: str, pref_path: str) -> bool:
    """Validate data format"""
    try:
        with open(sft_path) as f:
            sft = json.load(f)
        
        # Check SFT format
        required_sft = ["input", "output", "vtos"]
        if not all(k in sft[0] for k in required_sft):
            print(f"  ❌ SFT data missing required fields: {required_sft}")
            return False
        
        print(f"  ✓ SFT data: {len(sft)} examples")
        
        with open(pref_path) as f:
            pref = json.load(f)
        
        # Check preference format
        required_pref = ["context", "chosen", "rejected", "hierarchical_rewards"]
        if pref and not all(k in pref[0] for k in required_pref):
            print(f"  ❌ Preference data missing required fields: {required_pref}")
            return False
        
        print(f"  ✓ Preference data: {len(pref)} pairs")
        
        # Check reward keys
        if pref:
            hr = pref[0]["hierarchical_rewards"]
            valid_keys = {"tool_selection", "tool_execution", "response_quality", "user_satisfaction",
                         "relevance", "diversity", "engagement"}
            if not any(k in hr for k in valid_keys):
                print(f"  ❌ Unknown reward keys: {list(hr.keys())}")
                return False
            print(f"  ✓ Reward keys: {list(hr.keys())}")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Error: {e}")
        return False


if __name__ == "__main__":
    main()