# MAPK measurement benchmark

Three measurements per prediction. This synthetic benchmark compares MAPK-PP time points, technical repeats, and marker panels in the Kholodenko and Huang–Ferrell models.

- At noise σ = 0.03, history changed forecast RMSE by **−50.3%** in Kholodenko (200 s) and **+2.1%** in Huang–Ferrell (2 s) versus averaged repeats. [Results](huang_results/cross_model_summary.csv)
- At the same noise level, choosing two measurements after the first improved **0 of 4** model–target comparisons against protocol-only selection with the same options. [Results](sequential_results/summary.csv)

Check the saved results offline.

```bash
python3 results_assistant.py eval
```

[Methods and full results (Polish)](docs/benchmark-report-pl.md) · [ML pipeline and LLM results assistant](docs/ai-ml-llm.md)
