# House Price Prediction using Voting Regression

## 1. Overview
This project estimates the sale price of residential properties in King County, USA, from physical layout, structural quality, age and location. It is a supervised regression problem. The final model is a Voting Regressor that averages Random Forest, Gradient Boosting (GBM) and XGBoost.

| Item | Detail |
|---|---|
| Dataset | `kc_house_data.csv` |
| Size | 21,613 rows, 21 columns |
| Period of sales | May 2014 to May 2015 |
| Target | `price` |
| Data quality | No missing values, no duplicate rows, 177 repeat sales of the same house |

## 2. Files
| File | Purpose |
|---|---|
| `House_Price_Prediction_Voting_Regressor.ipynb` | Complete notebook with code and outputs |
| `README.md` | This document |

## 3. How to run in Google Colab
1. Open https://colab.research.google.com and upload the notebook.
2. Select Runtime > Run all.
3. Upload `kc_house_data.csv` when prompted.
4. Allow roughly 15 to 30 minutes on a free CPU runtime, mostly for model tuning.

Numbers may differ slightly from the saved outputs because library versions differ.

## 4. Work done

### 4.1 Core project
1. **Libraries and data:** imported the data and checked shape, types, statistics and missing values.
2. **Exploratory analysis:** count distributions, area histograms, price box plots and a correlation matrix.
3. **Preprocessing and feature engineering:** house age, renovation indicators, zipcode encoding, coordinate bins and size ratios.
4. **Model comparison:** Linear Regression, Lasso, Ridge, K-Neighbors, Decision Tree, Gradient Boosting, Random Forest and XGBoost.
5. **Ensemble:** tuned the top three with randomized search and combined them with equal weights.
6. **Explainability:** SHAP summary, heatmap and waterfall plots.
7. **Inference:** a function that predicts the price of a new house.

### 4.2 New features added
| Feature | Description |
|---|---|
| `dist_to_downtown_km` | Distance from the house to downtown Seattle |
| `living_vs_neighbors` | Living area relative to the 15 nearest houses |
| `grade_x_living` | Construction grade multiplied by living area |
| `sale_month` | Month in which the house was sold |

### 4.3 Other additions
- Price map by latitude and longitude, and a view of the target's skew.
- Comparison of the model with and without the new features.
- Error analysis: actual against predicted, residuals, and error by price band.
- An approximate 80% price range for each prediction.
- Permutation importance alongside SHAP.

### 4.4 Code refinements
| Earlier script | Refined version | Reason |
|---|---|---|
| Zipcode mean price computed on all data before the split | `TargetEncoder` inside the pipeline | Removes leakage of test prices into training features |
| Model trained on raw price | Model trained on log(price) | Price is heavily skewed (4.02, against 0.43 after log) |
| Top three chosen using test R2 | Chosen using cross-validation | Keeps the test set for evaluation only |
| Age calculated from 2026 | Age calculated from the sale date | Reflects the house at the time of sale |
| Exact `lat` and `long` dropped | Kept along with the bins | Preserves location detail |
| 33-bedroom record left as is | Corrected to 3 | Treated as a typing error |
| Linear and distance models unscaled | Scaled | Fairer comparison |
| Separate `zip_means.pkl` and repeated feature code | One saved pipeline and one feature function | Training and inference stay consistent |

The hyperparameter search was also made smaller than in the earlier script (3 folds and 5 to 10 candidates, instead of 5 folds and 20) to reduce running time. A wider search may improve the scores.

## 5. Results

### 5.1 Baseline models
| Model | CV R2 | Test R2 | Test RMSE | Test MAE |
|---|---|---|---|---|
| XGBoost | 0.883 | 0.891 | 128,635 | 68,017 |
| Gradient Boosting | 0.880 | 0.895 | 125,884 | 70,605 |
| Random Forest | 0.866 | 0.885 | 131,665 | 69,794 |
| Ridge | 0.863 | 0.829 | 160,683 | 84,294 |
| Linear Regression | 0.863 | 0.829 | 160,669 | 84,297 |
| Lasso | 0.861 | 0.824 | 163,157 | 84,287 |
| K-Neighbors | 0.814 | 0.813 | 168,354 | 86,985 |
| Decision Tree | 0.754 | 0.775 | 184,268 | 100,019 |

### 5.2 Tuned models and ensemble (test set)
| Model | Train R2 | Test R2 | Test RMSE | Test MAE | Median error |
|---|---|---|---|---|---|
| Random Forest | 0.978 | 0.880 | 134,658 | 69,995 | 8.6% |
| Gradient Boosting | 0.935 | 0.906 | 119,162 | 65,663 | 8.5% |
| XGBoost | 0.936 | 0.900 | 123,076 | 65,466 | 8.5% |
| **Voting Regressor** | **0.957** | **0.911** | **115,716** | **63,533** | **8.1%** |

All money values are in US dollars.

### 5.3 Effect of the new features
| Feature set (XGBoost, cross-validation) | R2 | RMSE | MAE |
|---|---|---|---|
| Without new features | 0.8901 | 119,754 | 64,252 |
| With new features | 0.8895 | 120,146 | 63,042 |

The new features lowered the average error (MAE) by about 1.9%, but did not improve R2 or RMSE. `grade_x_living` and `dist_to_downtown_km` rank among the most important inputs in the final model, which suggests they express information already present in the original columns in a more direct form. Their main value here is interpretability, not a large gain in accuracy.

### 5.4 Error by price band
| Price band | Mean absolute error | Mean percentage error |
|---|---|---|
| Lowest 20% | 35,216 | 16.0% |
| Low | 35,185 | 10.2% |
| Middle | 43,323 | 9.5% |
| High | 58,916 | 9.7% |
| Highest 20% | 145,314 | 12.7% |

### 5.5 Sample prediction
The sample home (3 bedrooms, 2.5 bathrooms, 2,000 sqft, zipcode 98001) is valued at about **$301,105**, with an approximate 80% range of **$251,595 to $358,874**.

## 6. Conclusion
The Voting Regressor gave the best test results of all models tried, with R2 of 0.911 and a typical (median) error of about 8%. The gain over the best single tuned model is modest: R2 rose from 0.906 to 0.911, and RMSE fell by about 3%.

The strongest price drivers are quality-adjusted size, zipcode and distance from downtown, followed by grade, living area, waterfront and view. Tree-based ensembles clearly outperformed the linear, neighbor and single-tree models on the test set.

The model is suitable as a first estimate that supports a human valuer. It is less reliable for the cheapest and most expensive houses, and it should not be the only basis for a pricing decision.

## 7. Limitations
- The data covers 2014 to 2015 in one county, so predictions do not reflect current prices or other regions.
- Interior condition, school quality, crime and interest rates are not in the data.
- Repeat sales of the same house can fall in both the training and test sets, which may make scores slightly optimistic.
- The train R2 (0.957) is higher than the test R2 (0.911), which indicates some overfitting, mainly from Random Forest.
- The price range is estimated from overall errors, so it does not widen for unusual houses.
- The saved model file is large (about 150 MB) because of the deep Random Forest.

## 8. Future improvements
- Run a wider hyperparameter search and tune the ensemble weights.
- Try LightGBM or CatBoost, and compare stacking with voting.
- Add external data such as school ratings and transit access.
- Retrain on recent sales and deploy as a web application.
