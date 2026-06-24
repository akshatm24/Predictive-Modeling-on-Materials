#!/usr/bin/env python3
"""Step 1: Data Loading and Preparation."""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils import set_seed, get_logger, Config
from src.data import load_thermal_data, clean_thermal_data, check_data_quality, stratified_train_test_split
from src.utils.helpers import save_dataframe

logger = get_logger(__name__)


def main():
    """Execute data preparation step."""
    logger.info("="*60)
    logger.info("STEP 1: Data Loading and Preparation")
    logger.info("="*60)
    
    # Set seed for reproducibility
    set_seed(Config.SEED)
    
    # Load raw data
    logger.info(f"Loading data from {Config.DATA_PATH}")
    if not Config.DATA_PATH.exists():
        logger.error(f"Data file not found: {Config.DATA_PATH}")
        logger.error("Please place thermal_data.xlsx in data/raw/")
        return False
    
    df = load_thermal_data(Config.DATA_PATH)
    logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns")
    
    # Check initial data quality
    logger.info("\nInitial Data Quality:")
    check_data_quality(df)
    
    # Clean data
    logger.info("\nCleaning data...")
    df = clean_thermal_data(df)
    
    # Check cleaned data quality
    logger.info("\nCleaned Data Quality:")
    check_data_quality(df)
    
    # Split into train and test
    logger.info(f"\nSplitting data (test_size={Config.TEST_SIZE})...")
    train_df, test_df = stratified_train_test_split(
        df,
        test_size=Config.TEST_SIZE,
        random_state=Config.SEED,
    )
    
    # Save processed data
    logger.info("\nSaving processed data...")
    Config.PROCESSED_DATA_PATH.mkdir(parents=True, exist_ok=True)
    
    save_dataframe(df, Config.PROCESSED_DATA_PATH / "thermal_data_cleaned.csv")
    save_dataframe(train_df, Config.PROCESSED_DATA_PATH / "train_data.csv")
    save_dataframe(test_df, Config.PROCESSED_DATA_PATH / "test_data.csv")
    
    logger.info("\nData Preparation Complete!")
    logger.info(f"Total samples: {len(df)}")
    logger.info(f"Training samples: {len(train_df)}")
    logger.info(f"Test samples: {len(test_df)}")
    logger.info(f"\nProcessed data saved to: {Config.PROCESSED_DATA_PATH}")
    
    return True


if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except Exception as e:
        logger.error(f"Error in data preparation: {e}", exc_info=True)
        sys.exit(1)
