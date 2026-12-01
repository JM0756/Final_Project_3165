# Model Comparison

Validation and held-out test performance for the selected Ridge and MLPRegressor models. Hyperparameter selection used only training folds; the validation set selected the reported Ridge preprocessing variant and diagnostic best model.

| Model | Validation RMSE | Test RMSE | Test MAE | Test R^2 | Uncapped Test RMSE | Capped Test RMSE | Training Time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ridge | 0.6839 | 0.6609 | 0.4805 | 0.6697 | 0.5899 | 1.5161 | 0.0024 |
| MLPRegressor | 0.5404 | 0.5049 | 0.3476 | 0.8072 | 0.4663 | 1.0202 | 1.7610 |
