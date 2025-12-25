#!/usr/bin/env python3
"""
HARPO-MT v2: Standalone Evaluation Script

Run comprehensive evaluation on a trained model checkpoint.

Usage:
    # Evaluate final checkpoint
    python run_evaluation.py --checkpoint ./harpo_deepseek_output/checkpoints/final
    
    # Evaluate specific checkpoint with custom test data
    python run_evaluation.py \
        --checkpoint ./harpo_deepseek_output/checkpoints/final \
        --sft sft_data.json \
        --pref preference_data.json \
        --max-samples 200
    
    # Single GPU evaluation
    CUDA_VISIBLE_DEVICES=0 python run_evaluation.py --checkpoint ./harpo_deepseek_output/checkpoints/final

Evaluations performed:
    1. Generation Quality (BLEU, ROUGE, Distinct-n)
    2. User Satisfaction (simulated satisfaction scores)
    3. Preference Ranking (chosen vs rejected)
    4. STAR Reasoning Quality (thought depth, coherence)
    5. MAVEN Agent Collaboration (agreement, ensemble)
    6. Scientific Ranking Protocol (Recall@K, MRR, NDCG)
"""

import argparse
import json
import os
import sys
from datetime import datetime

# Set offline mode BEFORE importing transformers
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch


def main():
    parser = argparse.ArgumentParser(description="HARPO-MT v2 Evaluation")
    parser.add_argument("--checkpoint", required=True, 
                        help="Path to checkpoint (e.g., ./harpo_deepseek_output/checkpoints/final)")
    parser.add_argument("--sft", default="sft_data.json", help="SFT data path")
    parser.add_argument("--pref", default="preference_data.json", help="Preference data path")
    parser.add_argument("--test-data", default=None, 
                        help="Explicit test data path (overrides --sft split)")
    parser.add_argument("--output", default=None, 
                        help="Output directory for results (default: checkpoint_dir/evaluation)")
    parser.add_argument("--max-samples", type=int, default=100, 
                        help="Max samples per evaluation (default: 100)")
    parser.add_argument("--test-split", type=float, default=0.1, 
                        help="Test split ratio (default: 0.1)")
    parser.add_argument("--clear-cache", action="store_true",
                        help="Clear evaluation cache and re-run all evaluations")
    parser.add_argument("--device", default=None,
                        help="Device to use (default: auto-detect)")
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("HARPO-MT v2: Comprehensive Evaluation")
    print("=" * 70)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Checkpoint: {args.checkpoint}")
    
    # Validate checkpoint
    if not os.path.exists(args.checkpoint):
        print(f"ERROR: Checkpoint not found: {args.checkpoint}")
        sys.exit(1)
    
    base_model_path = os.path.join(args.checkpoint, "base_model")
    components_path = os.path.join(args.checkpoint, "components.pt")
    
    if not os.path.exists(base_model_path):
        print(f"ERROR: base_model not found in checkpoint: {base_model_path}")
        sys.exit(1)
    
    print(f"✓ Found base_model at: {base_model_path}")
    
    if os.path.exists(components_path):
        print(f"✓ Found components.pt")
    else:
        print(f"⚠ Warning: components.pt not found (auxiliary modules will be random)")
    
    # Set device
    if args.device:
        device = args.device
    elif torch.cuda.is_available():
        device = "cuda"
        print(f"✓ Using CUDA: {torch.cuda.get_device_name(0)}")
    else:
        device = "cpu"
        print("⚠ Using CPU (this will be slow)")
    
    # Set output directory
    if args.output is None:
        args.output = os.path.join(args.checkpoint, "evaluation")
    os.makedirs(args.output, exist_ok=True)
    print(f"Output directory: {args.output}")
    
    # Clear cache if requested
    if args.clear_cache:
        cache_dir = os.path.join(args.output, "eval_cache")
        if os.path.exists(cache_dir):
            import shutil
            shutil.rmtree(cache_dir)
            print(f"✓ Cleared evaluation cache: {cache_dir}")
    
    # Load test data
    print("\n[Step 1] Loading test data...")
    
    # Check if explicit test data is provided
    if args.test_data and os.path.exists(args.test_data):
        print(f"  Using explicit test data: {args.test_data}")
        with open(args.test_data) as f:
            test_sft = json.load(f)
        
        # For preference data, try to find preference_data.json in same directory
        test_data_dir = os.path.dirname(args.test_data)
        pref_path = os.path.join(test_data_dir, "preference_data.json")
        if os.path.exists(pref_path):
            with open(pref_path) as f:
                pref_data = json.load(f)
            test_pref = pref_data[int(len(pref_data) * 0.9):]  # Last 10%
        elif os.path.exists(args.pref):
            with open(args.pref) as f:
                pref_data = json.load(f)
            test_pref = pref_data[int(len(pref_data) * 0.9):]
        else:
            test_pref = []
            print("  ⚠ No preference data found - skipping preference evaluation")
    else:
        # Use SFT data with split
        if not os.path.exists(args.sft):
            print(f"ERROR: SFT data not found: {args.sft}")
            sys.exit(1)
        
        with open(args.sft) as f:
            sft_data = json.load(f)
        
        if os.path.exists(args.pref):
            with open(args.pref) as f:
                pref_data = json.load(f)
        else:
            pref_data = []
        
        # Split into test sets
        test_split = args.test_split
        test_sft = sft_data[int(len(sft_data) * (1 - test_split)):]
        test_pref = pref_data[int(len(pref_data) * (1 - test_split)):] if pref_data else []
    
    print(f"  SFT test samples: {len(test_sft)}")
    print(f"  Preference test pairs: {len(test_pref)}")
    
    # Load model
    print("\n[Step 2] Loading model from checkpoint...")
    
    from config import ModelConfig, TrainingConfig
    from model import HARPOMTv2
    
    # Create configs
    model_config = ModelConfig(
        model_name=base_model_path,  # Load from checkpoint
        use_flash_attention=True
    )
    training_config = TrainingConfig()
    
    # Initialize model
    model = HARPOMTv2(model_config, training_config)
    model.load_base_model(device)
    
    # Load component weights if available
    if os.path.exists(components_path):
        print(f"Loading component weights from: {components_path}")
        checkpoint = torch.load(components_path, map_location=device)
        
        components = [
            ("bridge", "bridge_state_dict"),
            ("star", "star_state_dict"),
            ("charm", "charm_state_dict"),
            ("maven", "maven_state_dict"),
            ("vto_head", "vto_head_state_dict"),
            ("recommendation_head", "recommendation_head_state_dict"),
        ]
        
        for component_name, state_dict_key in components:
            if state_dict_key in checkpoint:
                component = getattr(model, component_name, None)
                if component is not None:
                    try:
                        component.load_state_dict(checkpoint[state_dict_key])
                        print(f"  ✓ Loaded {component_name}")
                    except Exception as e:
                        print(f"  ⚠ Failed to load {component_name}: {e}")
    
    model.eval()
    print(f"✓ Model loaded successfully")
    
    # Run evaluation
    print("\n[Step 3] Running comprehensive evaluation...")
    
    from evaluation import HARPOMTv2Evaluator
    
    eval_cache_dir = os.path.join(args.output, "eval_cache")
    os.makedirs(eval_cache_dir, exist_ok=True)
    
    evaluator = HARPOMTv2Evaluator(model, device)
    
    results = evaluator.run_full_evaluation(
        test_sft, 
        test_pref,
        max_samples=args.max_samples,
        cache_dir=eval_cache_dir
    )
    
    # Save results
    print("\n[Step 4] Saving results...")
    
    results_path = os.path.join(args.output, "evaluation_results.json")
    
    def serialize_for_json(obj):
        """Convert dataclasses and enums to JSON-serializable format"""
        if hasattr(obj, 'value'):  # Enum
            return obj.value
        elif hasattr(obj, '__dict__'):
            return {k: serialize_for_json(v) for k, v in obj.__dict__.items()}
        elif isinstance(obj, dict):
            return {k: serialize_for_json(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [serialize_for_json(item) for item in obj]
        elif isinstance(obj, float):
            if obj != obj:  # NaN check
                return None
            return obj
        else:
            return obj
    
    from dataclasses import asdict
    with open(results_path, "w") as f:
        json.dump(serialize_for_json(asdict(results)), f, indent=2)
    
    print(f"✓ Results saved to: {results_path}")
    
    # Print summary
    print("\n" + "=" * 70)
    print("EVALUATION RESULTS SUMMARY")
    print("=" * 70)
    
    print("\n📊 PRIMARY METRICS - Recommendation Quality:")
    print(f"  User Satisfaction:     {results.user_satisfaction:.4f}")
    print(f"  Engagement Score:      {results.engagement_score:.4f}")
    
    print("\n📈 RANKING METRICS (Standard for Papers):")
    print(f"  Recall@1:              {results.recall_at_1:.4f}")
    print(f"  Recall@5:              {results.recall_at_5:.4f}")
    print(f"  Recall@10:             {results.recall_at_10:.4f}")
    print(f"  Recall@20:             {results.recall_at_20:.4f}")
    print(f"  Recall@50:             {results.recall_at_50:.4f}")
    print(f"  MRR:                   {results.mrr:.4f}")
    print(f"  MRR@10:                {results.mrr_at_10:.4f}")
    print(f"  MRR@20:                {results.mrr_at_20:.4f}")
    print(f"  NDCG@1:                {results.ndcg_at_1:.4f}")
    print(f"  NDCG@5:                {results.ndcg_at_5:.4f}")
    print(f"  NDCG@10:               {results.ndcg_at_10:.4f}")
    print(f"  NDCG@20:               {results.ndcg_at_20:.4f}")
    print(f"  Hit Rate@1:            {results.hit_rate_at_1:.4f}")
    print(f"  Hit Rate@5:            {results.hit_rate_at_5:.4f}")
    print(f"  Hit Rate@10:           {results.hit_rate_at_10:.4f}")
    
    print("\n📝 GENERATION QUALITY:")
    print(f"  BLEU-1:                {results.bleu_1:.4f}")
    print(f"  BLEU-2:                {results.bleu_2:.4f}")
    print(f"  BLEU-3:                {results.bleu_3:.4f}")
    print(f"  BLEU-4:                {results.bleu_4:.4f}")
    print(f"  ROUGE-L:               {results.rouge_l:.4f}")
    print(f"  Distinct-1:            {results.distinct_1:.4f}")
    print(f"  Distinct-2:            {results.distinct_2:.4f}")
    
    print("\n🔧 VTO/TOOL ACCURACY:")
    print(f"  VTO Precision:         {results.vto_precision:.4f}")
    print(f"  VTO Recall:            {results.vto_recall:.4f}")
    print(f"  VTO F1:                {results.vto_f1:.4f}")
    print(f"  Tool Selection Acc:    {results.tool_selection_accuracy:.4f}")
    
    print("\n🧠 REASONING QUALITY (STAR):")
    print(f"  Reasoning Depth:       {results.reasoning_depth:.4f}")
    print(f"  Thought Quality:       {results.thought_quality:.4f}")
    print(f"  Backtrack Rate:        {results.backtrack_rate:.4f}")
    
    print("\n🤝 AGENT COLLABORATION (MAVEN):")
    print(f"  Agent Agreement Rate:  {results.agent_agreement_rate:.4f}")
    
    print("\n📈 PREFERENCE RANKING:")
    print(f"  Preference Accuracy:   {results.preference_accuracy:.4f}")
    print(f"  Reward Margin:         {results.reward_margin:.4f}")
    
    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE!")
    print("=" * 70)
    print(f"Full results: {results_path}")
    print(f"Cache dir: {eval_cache_dir}")
    
    # Return results for programmatic use
    return results


if __name__ == "__main__":
    main()