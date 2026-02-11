# Quick Start Guide

## Setup (One-time)

```bash
# 1. Create virtual environment
python3 -m venv venv

# 2. Activate virtual environment
source venv/bin/activate

# 3. Install dependencies
pip install pdfplumber pandas numpy python-Levenshtein
```

## Run the Pipeline

```bash
# Basic usage (uses default PDFs)
python main.py

# With custom parameters
python main.py --min-confidence 0.6 --top-n 10

# See all options
python main.py --help
```

## Output Files

After running, you'll get:

1. **matches.csv** - Tabular results
   ```csv
   productA_id,productB_id,confidence,explanation
   4606027V_0,304000_11,0.920,"Gauge 21G match; Length ~25mm"
   ```

2. **matches.json** - Detailed JSON with scores
   ```json
   {
     "productA_id": "4606027V_0",
     "productB_id": "304000_11",
     "confidence": 0.920,
     "explanation": "Gauge 21G match; Length ~25mm",
     "match_details": {
       "gauge_match": true,
       "scores": {"gauge": 1.0, "length": 0.95}
     }
   }
   ```

3. **report.txt** - Human-readable analysis

## Understanding the Output

### Confidence Scores

- **≥0.8** (High): Very likely equivalent - Safe to use
- **0.6-0.8** (Medium): Probably equivalent - Review recommended
- **0.4-0.6** (Low): Possibly equivalent - Manual verification needed
- **<0.4** (Very Low): Likely not equivalent - Use with caution

### Explanation Format

```
"Gauge 21G match; Length ~40mm / 40mm; Color grün match | Differences: safety features differ"
```

Breakdown:
- **Before |** = What matched
- **After |** = What didn't match

## Files Overview

| File | Purpose |
|------|---------|
| `main.py` | Main entry point - run this |
| `final_extractor.py` | PDF extraction logic |
| `product_matcher.py` | Matching algorithm |
| `complete_pipeline.py` | Alternative full pipeline |
| `README.md` | Full documentation |
| `SOLUTION_SUMMARY.md` | Technical deep dive |

## Customization

### Adjust Matching Sensitivity

Edit in `main.py` or pass as arguments:

```python
# Stricter matching
python main.py --tolerance-mm 3.0 --tolerance-ml 0.05

# More lenient
python main.py --tolerance-mm 10.0 --tolerance-ml 0.2

# Higher confidence threshold
python main.py --min-confidence 0.7
```

### Modify Feature Weights

Edit `product_matcher.py`:

```python
self.weights = {
    'gauge': 0.30,    # Increased from 0.25
    'length': 0.25,   # Increased from 0.20
    'size': 0.20,
    'diameter': 0.10, # Decreased from 0.15
    'luer_type': 0.10,
    'color': 0.03,    # Decreased from 0.05
    'safety': 0.02,   # Decreased from 0.05
}
```

## Troubleshooting

### "No products extracted"

- Check PDF paths are correct
- Ensure PDFs contain extractable text (not scanned images)
- Try running `python analyze_pdfs.py` to see raw text

### "All matches have 1.0 confidence but look wrong"

- Products might be too different (syringes vs needles)
- Adjust `min_confidence` higher to filter noise
- Check if catalogs have comparable products

### "ImportError: No module named 'pdfplumber'"

- Activate virtual environment: `source venv/bin/activate`
- Install dependencies: `pip install -r requirements.txt`

## Next Steps

1. **Review top matches** - Are they correct?
2. **Adjust parameters** - Tune for your use case
3. **Validate results** - Compare with manual matching
4. **Provide feedback** - Label correct/incorrect matches
5. **Iterate** - Improve weights and tolerances based on feedback

## Example Workflow

```bash
# 1. Quick test with high confidence
python main.py --min-confidence 0.8 --top-n 20

# 2. Review matches.csv
# 3. Adjust if needed

# 4. Full run with medium confidence
python main.py --min-confidence 0.5 --output-csv final_matches.csv

# 5. Manual review of medium confidence matches
# 6. Export validated results
```

## Support

For issues or questions:
- Check [README.md](README.md) for detailed documentation
- See [SOLUTION_SUMMARY.md](SOLUTION_SUMMARY.md) for technical details
- Review code comments in source files
