# Notebooks

Thin Kaggle/Colab execution wrappers should live here and delegate all logic to
`src/` via the CLI:

```bash
python -m src.cli p0 --config configs/base.yaml --thresholds configs/clean_thresholds.yaml
```

Do not duplicate preprocessing, splitting, or modeling code inside notebooks.
