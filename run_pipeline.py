#!/usr/bin/env python3
"""
Main End-to-End Pipeline Runner

This script orchestrates the complete thermal conductivity prediction pipeline:
1. Data Loading and Preparation
2. Track A Model Training (internal descriptors)
3. Track B Model Training (matminer features)
4. Model Interpretability Analysis
5. SHAP Explanations
6. CGCNN Deep Learning (optional)
7. Results Compilation and Reporting
"""

import sys
import time
import subprocess
from pathlib import Path
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils import set_seed, get_logger, Config, ensure_directory

logger = get_logger(__name__)


def run_step(script_path: Path, step_name: str) -> bool:
    """
    Run a pipeline step script.
    
    Args:
        script_path: Path to the step script.
        step_name: Name of the step for logging.
        
    Returns:
        bool: True if successful, False otherwise.
    """
    logger.info("\n" + "="*70)
    logger.info(f"Running: {step_name}")
    logger.info("="*70)
    
    try:
        result = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=project_root,
            capture_output=False,
            check=False,
        )
        
        if result.returncode == 0:
            logger.info(f"✓ {step_name} completed successfully")
            return True
        else:
            logger.error(f"✗ {step_name} failed with return code {result.returncode}")
            return False
    except Exception as e:
        logger.error(f"✗ Error running {step_name}: {e}")
        return False


def main():
    """Execute the complete end-to-end pipeline."""
    start_time = time.time()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    logger.info("\n" + "="*70)
    logger.info("THERMAL CONDUCTIVITY PREDICTION PIPELINE")
    logger.info("="*70)
    logger.info(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Seed: {Config.SEED}")
    logger.info(f"Cross-validation folds: {Config.N_SPLITS}")
    logger.info("="*70)
    
    # Set seed for reproducibility
    set_seed(Config.SEED)
    
    # Ensure output directories exist
    ensure_directory(Config.MODELS_DIR)
    ensure_directory(Config.RESULTS_DIR)
    ensure_directory(Config.PLOTS_DIR)
    ensure_directory(Config.REPORTS_DIR)
    ensure_directory(Config.LOGS_DIR)
    
    # Create step log
    steps_completed = []
    steps_failed = []
    
    # Step 1: Data Preparation
    logger.info("\n[Step 1/7] Data Loading and Preparation")
    step1_script = project_root / "scripts" / "step_data_preparation.py"
    if step1_script.exists():
        if run_step(step1_script, "Data Preparation"):
            steps_completed.append("Data Preparation")
        else:
            steps_failed.append("Data Preparation")
            logger.error("Pipeline halted: Data preparation failed")
            return False
    else:
        logger.warning(f"Step script not found: {step1_script}")
    
    # Step 2a: Track A Models
    if Config.RUN_TRACK_A:
        logger.info("\n[Step 2/7] Track A Model Training")
        step2a_script = project_root / "scripts" / "step_track_a_models.py"
        if step2a_script.exists():
            if run_step(step2a_script, "Track A Models"):
                steps_completed.append("Track A Models")
            else:
                steps_failed.append("Track A Models")
        else:
            logger.warning(f"Step script not found: {step2a_script}")
    
    # Step 2b: Track B Models
    if Config.RUN_TRACK_B:
        logger.info("\n[Step 3/7] Track B Model Training")
        step2b_script = project_root / "scripts" / "step_track_b_models.py"
        if step2b_script.exists():
            if run_step(step2b_script, "Track B Models"):
                steps_completed.append("Track B Models")
            else:
                steps_failed.append("Track B Models")
        else:
            logger.warning(f"Step script not found: {step2b_script}")
    
    # Step 3: Interpretability
    if Config.RUN_INTERPRETABILITY:
        logger.info("\n[Step 4/7] Model Interpretability")
        step3_script = project_root / "scripts" / "step_interpretability.py"
        if step3_script.exists():
            if run_step(step3_script, "Interpretability Analysis"):
                steps_completed.append("Interpretability Analysis")
            else:
                steps_failed.append("Interpretability Analysis")
        else:
            logger.warning(f"Step script not found: {step3_script}")
    
    # Step 4: SHAP Analysis
    if Config.RUN_SHAP:
        logger.info("\n[Step 5/7] SHAP Analysis")
        step4_script = project_root / "scripts" / "step_shap_analysis.py"
        if step4_script.exists():
            if run_step(step4_script, "SHAP Analysis"):
                steps_completed.append("SHAP Analysis")
            else:
                steps_failed.append("SHAP Analysis")
        else:
            logger.warning(f"Step script not found: {step4_script}")
    
    # Step 5: CGCNN (optional)
    if Config.RUN_CGCNN:
        logger.info("\n[Step 6/7] CGCNN Deep Learning")
        logger.info("CGCNN is optional and requires GPU. Skipping for now.")
        logger.info("To run CGCNN, implement scripts/step_cgcnn.py")
    
    # Final Summary
    elapsed = time.time() - start_time
    
    logger.info("\n" + "="*70)
    logger.info("PIPELINE EXECUTION SUMMARY")
    logger.info("="*70)
    logger.info(f"Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Total execution time: {elapsed:.1f} seconds ({elapsed/60:.1f} minutes)")
    logger.info("")
    logger.info(f"✓ Steps Completed ({len(steps_completed)}):")
    for step in steps_completed:
        logger.info(f"    • {step}")
    
    if steps_failed:
        logger.warning(f"\n✗ Steps Failed ({len(steps_failed)}):")
        for step in steps_failed:
            logger.warning(f"    • {step}")
    
    logger.info("\n" + "="*70)
    logger.info("OUTPUT DIRECTORIES:")
    logger.info("="*70)
    logger.info(f"  Models:     {Config.MODELS_DIR}")
    logger.info(f"  Results:    {Config.RESULTS_DIR}")
    logger.info(f"  Plots:      {Config.PLOTS_DIR}")
    logger.info(f"  Reports:    {Config.REPORTS_DIR}")
    logger.info(f"  Logs:       {Config.LOGS_DIR}")
    logger.info("="*70)
    
    success = len(steps_failed) == 0 and len(steps_completed) > 0
    if success:
        logger.info("\n✓ PIPELINE COMPLETED SUCCESSFULLY!")
    else:
        logger.error("\n✗ PIPELINE COMPLETED WITH ERRORS")
    
    return success


if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except Exception as e:
        logger.error(f"Unexpected error in pipeline: {e}", exc_info=True)
        sys.exit(1)
