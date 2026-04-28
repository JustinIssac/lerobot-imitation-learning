#!/usr/bin/env python3
"""
Checkpoint Testing Tool for EE5108 SO101 ACT Policy
Runs automated trials on a checkpoint and logs results.

Usage:
    python test_checkpoint.py --checkpoint 040000 --trials 5
    python test_checkpoint.py --checkpoint 020000 --trials 10 --compare
"""

import subprocess
import json
import time
import argparse
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
import csv

# === CONFIG ===
REPO_ROOT = Path.home() / "lerobot_mujoco_sim"
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints" / "act_so101_sim" / "checkpoints"
DATA_ROOT = REPO_ROOT / "data" / "so101_scripted_40"
RESULTS_DIR = REPO_ROOT / "test_results"
DEPLOY_SCRIPT = REPO_ROOT / "scripts" / "deploy" / "deploy_act.py"

# === SETUP ===
RESULTS_DIR.mkdir(exist_ok=True)


class CheckpointTester:
    """Manages checkpoint testing and result logging."""
    
    def __init__(self, checkpoint_step: str, num_trials: int = 5, timeout: int = 300):
        self.checkpoint_step = checkpoint_step
        self.num_trials = num_trials
        self.timeout = timeout
        self.checkpoint_path = CHECKPOINTS_DIR / checkpoint_step / "pretrained_model"
        self.results: List[Dict] = []
        self.timestamp = datetime.now().isoformat()
        
        # Validate checkpoint exists
        if not self.checkpoint_path.exists():
            raise ValueError(f"Checkpoint not found: {self.checkpoint_path}")
        print(f"✓ Checkpoint found: {self.checkpoint_path}")
    
    def run_trial(self, trial_num: int) -> Dict:
        """
        Run a single deployment trial.
        Returns: dict with trial results
        """
        print(f"\n  [Trial {trial_num + 1}/{self.num_trials}] Running...", end=" ", flush=True)
        start_time = time.time()
        
        # Simple env setup — just set MUJOCO_GL, inherit everything else
        env = dict(subprocess.os.environ)
        env["MUJOCO_GL"] = "glfw"
        
        try:
            # Run deployment with timeout
            cmd = [
                "python", str(DEPLOY_SCRIPT),
                "--checkpoint", str(self.checkpoint_path),
                "--dataset-root", str(DATA_ROOT)
            ]
            
            result = subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                timeout=self.timeout,
                env=env
            )
            
            elapsed = time.time() - start_time
            
            # Simple check: if it exited cleanly, assume success
            success = result.returncode == 0
            failure_mode = None if success else "deploy_failed"
            
            trial_result = {
                "trial": trial_num + 1,
                "success": success,
                "failure_mode": failure_mode,
                "elapsed_seconds": round(elapsed, 2),
                "return_code": result.returncode,
                "timestamp": datetime.now().isoformat()
            }
            
            status_emoji = "✓" if success else "✗"
            mode_str = f" ({failure_mode})" if failure_mode else ""
            print(f"{status_emoji} ({elapsed:.1f}s{mode_str})")
            
            return trial_result
            
        except subprocess.TimeoutExpired:
            elapsed = time.time() - start_time
            print(f"✗ TIMEOUT ({elapsed:.1f}s, hung or unresponsive)")
            return {
                "trial": trial_num + 1,
                "success": False,
                "failure_mode": "timeout",
                "elapsed_seconds": round(elapsed, 2),
                "return_code": -1,
                "timestamp": datetime.now().isoformat()
            }
        except Exception as e:
            print(f"✗ ERROR: {e}")
            return {
                "trial": trial_num + 1,
                "success": False,
                "failure_mode": f"error: {str(e)[:30]}",
                "elapsed_seconds": round(time.time() - start_time, 2),
                "return_code": -1,
                "timestamp": datetime.now().isoformat()
            }
    
    def run_trials(self) -> None:
        """Run all trials for this checkpoint."""
        print(f"\n{'='*70}")
        print(f"Testing Checkpoint: {self.checkpoint_step}")
        print(f"Trials: {self.num_trials} | Timeout: {self.timeout}s ({self.timeout//60}m)")
        print(f"{'='*70}")
        
        for i in range(self.num_trials):
            trial_result = self.run_trial(i)
            self.results.append(trial_result)
            
            # Small delay between trials to avoid resource exhaustion
            if i < self.num_trials - 1:
                time.sleep(2)
    
    def save_results(self) -> Path:
        """Save results to JSON and CSV."""
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # JSON save
        json_file = RESULTS_DIR / f"checkpoint_{self.checkpoint_step}_{timestamp_str}.json"
        with open(json_file, "w") as f:
            json.dump({
                "checkpoint": self.checkpoint_step,
                "num_trials": self.num_trials,
                "timestamp": self.timestamp,
                "results": self.results
            }, f, indent=2)
        
        # CSV append (for comparison across all checkpoints)
        csv_file = RESULTS_DIR / "all_results.csv"
        with open(csv_file, "a", newline="") as f:
            writer = csv.writer(f)
            if f.tell() == 0:  # Write header if file is empty
                writer.writerow([
                    "checkpoint", "trial", "success", "failure_mode", 
                    "elapsed_seconds", "return_code", "timestamp"
                ])
            for result in self.results:
                writer.writerow([
                    self.checkpoint_step,
                    result["trial"],
                    result["success"],
                    result["failure_mode"],
                    result["elapsed_seconds"],
                    result["return_code"],
                    result["timestamp"]
                ])
        
        return json_file, csv_file
    
    def print_summary(self) -> None:
        """Print summary statistics."""
        if not self.results:
            print("\n⚠️  No results to summarize.")
            return
        
        successes = sum(1 for r in self.results if r["success"])
        success_rate = (successes / len(self.results)) * 100
        
        failure_modes = {}
        for r in self.results:
            mode = r["failure_mode"]
            failure_modes[mode] = failure_modes.get(mode, 0) + 1
        
        avg_time = sum(r["elapsed_seconds"] for r in self.results) / len(self.results)
        
        print(f"\n{'='*70}")
        print(f"SUMMARY: Checkpoint {self.checkpoint_step}")
        print(f"{'='*70}")
        print(f"Success Rate: {successes}/{self.num_trials} ({success_rate:.1f}%)")
        print(f"Avg Time/Trial: {avg_time:.1f}s")
        
        if failure_modes:
            print(f"\nFailure Breakdown:")
            for mode, count in sorted(failure_modes.items(), key=lambda x: -x[1]):
                pct = (count / self.num_trials) * 100
                print(f"  • {mode}: {count} ({pct:.1f}%)")
        
        print(f"{'='*70}\n")
    
    def compare_with_previous(self) -> None:
        """Compare this checkpoint with previous ones (if available)."""
        # Read all results
        csv_file = RESULTS_DIR / "all_results.csv"
        if not csv_file.exists():
            return
        
        checkpoint_stats = {}
        with open(csv_file, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                cp = row["checkpoint"]
                if cp not in checkpoint_stats:
                    checkpoint_stats[cp] = {"success": 0, "total": 0}
                checkpoint_stats[cp]["total"] += 1
                if row["success"].lower() == "true":
                    checkpoint_stats[cp]["success"] += 1
        
        if len(checkpoint_stats) < 2:
            return
        
        print(f"\n{'='*70}")
        print(f"COMPARISON: All Checkpoints Tested")
        print(f"{'='*70}")
        print(f"{'Checkpoint':<15} {'Success Rate':<20} {'Trials':<10}")
        print(f"-" * 45)
        
        for cp in sorted(checkpoint_stats.keys()):
            stats = checkpoint_stats[cp]
            rate = (stats["success"] / stats["total"]) * 100
            print(f"{cp:<15} {rate:>6.1f}% ({stats['success']}/{stats['total']})  {stats['total']:>3} trials")
        
        print(f"{'='*70}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Test ACT checkpoint performance with automated trials.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Test checkpoint 040000 with 5 trials
  python test_checkpoint.py --checkpoint 040000 --trials 5
  
  # Test 060000 with 10 trials and compare to previous
  python test_checkpoint.py --checkpoint 060000 --trials 10 --compare
  
  # Test with longer timeout (180 seconds)
  python test_checkpoint.py --checkpoint 040000 --trials 5 --timeout 180
        """
    )
    
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Checkpoint step (e.g., '040000', '020000')"
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=5,
        help="Number of trials to run (default: 5)"
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Timeout per trial in seconds (default: 300 = 5 min)"
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Show comparison with all previous checkpoints"
    )
    
    args = parser.parse_args()
    
    try:
        tester = CheckpointTester(args.checkpoint, args.trials, args.timeout)
        tester.run_trials()
        tester.print_summary()
        
        json_file, csv_file = tester.save_results()
        print(f"✓ Results saved:")
        print(f"  JSON: {json_file}")
        print(f"  CSV:  {csv_file}")
        
        if args.compare:
            tester.compare_with_previous()
        
        # Exit with success if any trials succeeded
        exit_code = 0 if any(r["success"] for r in tester.results) else 1
        sys.exit(exit_code)
        
    except ValueError as e:
        print(f"❌ Error: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n\n⏸️  Testing interrupted by user.", file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        print(f"❌ Unexpected error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
