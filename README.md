# VahanBima: Customer Lifetime Value (CLTV) Prediction

Predict the **customer lifetime value (CLTV)** of motor-insurance customers of VahanBima, so that customers can be segmented into tiers and offered personalised programs. The final model is **LightGBM** (an average of 5 seeds) on 16 correctly encoded features. It reaches a cross-validated **R² of 0.160 and an RMSE of about 83,000**. The two earlier notebooks reached 0.015 (XGBoost, because of bugs) and 0.149 (linear regression).

---

## 1. Problem statement

VahanBima is an Indian motor-insurance company. It wants to launch **personalised experience programs** (for example dedicated claim settlement and services at the doorstep) and to **segment its customers into tiers by their customer lifetime value (CLTV)**, so that the right customers get the right program.

The task is to build a **high performance and interpretable** model that predicts the CLTV of each customer from the customer and policy data.

- **Task:** regression, predicting `cltv` for every customer in the test set.
- **Metrics used in this project:** R² (the share of the variation of CLTV that the model explains; 0 means no better than the average) and RMSE (error in rupees). The official metric is not stated in the problem text, so both are shown.

## 2. Dataset

| File | Rows | Description |
|---|---|---|
| `train_BRCpofr.csv` | 89,392 | Customer and policy data plus the target `cltv` |
| `test_koRSKBP.csv` | 59,595 | The same columns without `cltv` |
| `sample_submission_1.csv` | 59,595 | Format of the submission file (a constant: the average training CLTV) |

| Column | Meaning |
|---|---|
| `id` | Row number of the customer |
| `gender`, `area` (Rural / Urban), `qualification` (Bachelor / High School / Others), `marital_status` (0 / 1) | Customer profile |
| `income` | Income range: `<=2L`, `2L-5L`, `5L-10L`, `More than 10L` |
| `vintage` | How long the customer has been with the company (values 0 to 8) |
| `claim_amount` | Claim amount of the customer |
| `num_policies` | `1` or `More than 1` |
| `policy` (A / B / C), `type_of_policy` (Silver / Gold / Platinum) | The policy |
| `cltv` | Target: customer lifetime value |

(The meaning of the columns is read from their names, because the problem text only describes the goal.)

What the data shows:
- There are no missing values, and the test set has exactly the same categories as the training set.
- CLTV is **right-skewed**: median about 66,400, mean 97,950, maximum 724,000 (skewness 2.75).
- The `id` is only a row number. The test ids continue after the training ids, so it carries no information and is **not used**.
- The strongest difference is the **number of policies**: customers with more than one policy have an average CLTV of about 120,700, against about 51,000 for customers with one policy. Urban customers (about 105,900) are worth more than rural ones (about 79,600).
- The correlation of `claim_amount` with CLTV is 0.18, and of `vintage` only 0.02.
- 26 rows are exact duplicates (ignoring the id). They are kept, because different customers can have identical data.

## 3. Approach

1. **Inspection:** missing values, categories in train and test, duplicates, skewness of the target.
2. **Encoding:**
   - `income` becomes an **ordered number** (in lakh rupees: 1.5, 3.5, 7.5, 12.5).
   - `num_policies`, `gender`, `area` become 0/1.
   - `policy`, `type_of_policy` and `qualification` become one-hot columns, built in the same way for train and test.
   - The `id` is not used.
3. **Validation:** 5-fold cross-validation on the whole training set. The two original notebooks were re-created with their own data preparation, so that they could be compared fairly.
4. **Models:** linear regression and LightGBM. A random forest, a model with interactions, a log target and blends were also tried and did not beat LightGBM.
5. **Interpretation:** linear regression coefficients and LightGBM importance.
6. **Final model:** the average of 5 LightGBM models with different seeds, trained on all customers.

## 4. Results

5-fold cross-validation (higher R² and lower RMSE are better):

| Model | R² | RMSE |
|---|---|---|
| Predicting the average CLTV | 0.000 | 90,613 |
| Version 1: XGBoost notebook | 0.015 | 89,949 |
| Version 1: linear regression notebook | 0.149 | 83,606 |
| Linear regression, corrected features | 0.152 | 83,454 |
| **LightGBM, corrected features (final)** | **0.160** | **83,027** |

**What drives CLTV**

| Feature | Effect |
|---|---|
| Number of policies (more than 1) | about **+65,000** rupees in the linear model, and about 76% of the LightGBM importance |
| Claim amount | about +3 rupees of CLTV per rupee claimed (14% of the importance) |
| Policy C / policy B | about +9,000 / -8,200 |
| Urban area | about +6,400 |
| Married | about -7,300 |
| Income, gender, vintage, type of policy, qualification | small once the other columns are known |

**Using the model for customer tiers.** The predicted CLTV (out-of-fold) is cut into 3 equal groups:

| Tier | Customers | Average actual CLTV |
|---|---|---|
| Tier 1 (highest) | 29,797 | 136,144 |
| Tier 2 | 29,796 | 105,982 |
| Tier 3 (lowest) | 29,799 | 51,736 |

The 20% of customers with the highest predicted CLTV have an average actual CLTV of 144,410 (all customers: 97,953) and hold 29% of the total CLTV.

**Is the performance good enough?** As a predictor of the **exact CLTV of one customer**, no: an R² of 0.16 means that most of the variation is not explained by the given columns. As a way of **ranking customers into tiers**, it is useful: the top tier is worth about 2.6 times the bottom tier. To improve it, VahanBima would need richer data, for example the number and history of claims, premiums, policy start and renewal dates, and how the customer interacts with the platform.

## 5. Important fixes: what was wrong in version 1

| # | Problem in version 1 | Why it was wrong | Fix |
|---|---|---|---|
| 1 | XGBoost notebook: `income` was cut to its first two characters (`5L`) and mapped to values that never match | Income became **missing for all 89,392 customers** | Ordered numbers for the income ranges |
| 2 | XGBoost notebook: `num_policies` and `type_of_policy` were still text when the text columns were removed | The **strongest feature (number of policies) was dropped** and the model reached R² 0.007 | 0/1 and one-hot columns |
| 3 | Linear regression notebook: income was turned into text and then label-encoded alphabetically (1.9, 10.1, 3.5, 7.5) | The codes do not follow the order of the incomes | Ordered numbers |
| 4 | Both notebooks used the `id` as a feature | The id is only a row number and the test ids lie outside the training range | Not used |
| 5 | Label encoders fitted again on the test data | The codes in test could differ from those in train | Same functions for train and test, one-hot columns |
| 6 | One random 60/40 split, a written validation score (89,028) that did not match the computed one (90,924) | Single split, copied numbers | 5-fold cross-validation |
| 7 | Text from another project under the charts (`Item_Outlet_Sales`, `Outlet_Size`), hard-coded `/train_BRCpofr.csv` paths | Misleading, and not runnable elsewhere | Clean notebook with relative paths |

The two original submissions also disagreed strongly (correlation about 0.3). The XGBoost one predicted values from 533 up to 419,000, while the corrected model predicts between about 42,600 and 189,800 (average 98,100, close to the training average of 97,950).

## 6. How to run

```bash
git clone <your-repo-url>
cd <repo-name>
pip install pandas numpy scikit-learn lightgbm xgboost matplotlib seaborn jupyter
jupyter notebook VahanBima_corrected.ipynb
```

Keep `train_BRCpofr.csv`, `test_koRSKBP.csv` and `sample_submission_1.csv` in the same folder as the notebook. Running all cells takes about 30 seconds and writes `submission_improved.csv`. The last cell of Step 8 compares with the two old submissions (`submission_XGBM.csv`, `submission_LR.csv`): remove that cell if you do not have those files.

## 7. Repository structure

```
├── VahanBima_corrected.ipynb               # final notebook, split into steps
├── train_BRCpofr.csv
├── test_koRSKBP.csv
├── sample_submission_1.csv
├── submission_vahanbima_improved.csv       # predictions (the notebook writes it as submission_improved.csv)
└── README.md
```

If you keep the first notebooks (`Vahan_Bima_XGBM.ipynb`, `Vahan_Bima_LR.ipynb`) and their submissions, move them to an `old_version/` folder.

## 8. Future improvements

- Ask VahanBima for richer data (claim counts and history, premiums, policy dates, platform interactions); this is the most likely way to improve beyond R² 0.16.
- Define the tiers together with the business (for example by CLTV thresholds in rupees) and test them on new customers.
- Confirm the official metric, and tune the model for it if it is not R² or RMSE.
- Check the model on a later period of customers once such data is available.

## 9. Tech stack

Python, pandas, NumPy, scikit-learn, LightGBM, XGBoost, Matplotlib, Seaborn, Jupyter Notebook.
