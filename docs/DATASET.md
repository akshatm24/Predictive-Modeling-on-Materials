# Dataset Documentation

## Overview

This project uses thermal conductivity data for various materials at 300K (TC_300). The dataset includes composition information and experimental thermal conductivity measurements.

## Data Format

### Required Columns

- **composition** (str): Chemical formula (e.g., "NaCl", "Cu2O")
- **TC_300** (float): Thermal conductivity at 300K in W/m-K

### Optional Columns

Materials properties that may be included:
- **density**: Material density (g/cm³)
- **band_gap**: Energy band gap (eV)
- **crystal_system**: Crystal structure type
- **space_group**: Space group number
- **element_count**: Number of unique elements

## File Location

Place your dataset at:
```
data/raw/thermal_data.xlsx
```

Supported formats:
- .xlsx (Excel) - Recommended
- .csv (CSV)
- .parquet (Parquet)

## Data Preparation

The data pipeline performs:

1. **Validation**
   - Checks for required columns
   - Validates chemical composition strings
   - Identifies missing values

2. **Cleaning**
   - Removes duplicate rows
   - Drops rows with missing thermal conductivity
   - Filters invalid compositions

3. **Preprocessing**
   - Imputes missing feature values
   - Scales numerical features
   - Handles outliers if needed

4. **Splitting**
   - Stratified train-test split (80-20 default)
   - Respects material groupings
   - Ensures reproducibility with fixed seed

## Quality Metrics

The preprocessor reports:
- Number of valid samples
- Percentage of missing values
- Thermal conductivity statistics (mean, std, min, max)
- Feature statistics and distributions

## Data Exploration

Perform exploratory data analysis:

```python
from src.data import load_thermal_data, check_data_quality

df = load_thermal_data("data/raw/thermal_data.xlsx")
quality = check_data_quality(df)
```

## Example Data

Minimal example structure:
```
composition,TC_300
NaCl,5.5
Cu2O,3.2
MgO,45.0
Al2O3,25.0
```

## Data Privacy

- All data used in this project is publicly available
- No sensitive information is included
- Citation of data sources is appreciated

## Troubleshooting

### File Not Found
```
Error: Data file not found at data/raw/thermal_data.xlsx
```
Solution: Ensure the file exists at the specified path or update `Config.DATA_PATH`

### Invalid Compositions
```
Warning: Invalid composition 'ABC' - skipped
```
Solution: Verify chemical formulas are correct (e.g., "NaCl" not "NA CL")

### Missing Values
```
Info: Dropped 10 rows with missing target values
```
Solution: Ensure all materials have TC_300 measurements

## Contributing Data

To contribute additional thermal conductivity data:
1. Prepare data in the required format
2. Document the source and measurement conditions
3. Include any relevant metadata
4. Create a pull request with the new data

---

For more information, see the main README.md
