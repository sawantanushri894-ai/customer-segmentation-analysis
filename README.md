# Customer Segmentation Analysis (Task 2)

## Overview
Customer segmentation analysis using **K-Means clustering** in Python (`scikit-learn`) to group customers based on demographics and purchasing behavior. Segmenting customers helps identify distinct buyer profiles to support targeted marketing, loyalty rewards, and retention strategies.

## Dataset & Features
The analysis uses demographic and behavioral attributes:
- **Demographics:** `Age`, `Gender`, `City`
- **Purchasing Behavior:** `Annual_Income_K`, `Spending_Score`, `Purchase_Frequency`, `Avg_Order_Value`, `Preferred_Category`

## Methodology
1. **Data Preprocessing:** Checked for missing values, encoded categorical fields, and standardized numeric features with `StandardScaler`.
2. **Optimal Cluster Selection:** Used the **Elbow Method (WCSS)** and **Silhouette Score** across cluster counts to evaluate cluster compactness and separation.
3. **Model Training:** Trained `KMeans` (`k-means++`) to assign each customer record to a segment (`Cluster` and `Segment_Label`).
4. **Visualization & Export:** Generated scatter plots and boxplots to inspect cluster characteristics and exported the final segmented dataset.

## Customer Segments
| Cluster | Segment Label | Key Characteristics | Suggested Action |
| :--- | :--- | :--- | :--- |
| **0** | High-Value Regulars | High income, strong spending score, high average order value | Priority loyalty perks and early access to new releases |
| **1** | Frequent Mid-Income Shoppers | Mid-range income, high purchase frequency, steady spend | Repeat-purchase rewards and value bundles |
| **2** | Budget Young Buyers | Younger demographic, lower average order value, price-sensitive | Seasonal offers, entry-level deals, and discounts |
| **3** | Selective High-Earners | High income, lower purchase frequency, selective spending | Personalized recommendations and targeted outreach |

## Project Files
- `customer_segmentation.py` — Main Python script for preprocessing, clustering, plotting, and exporting results.
- `customer_segments_final.csv` — Output dataset containing assigned clusters and segment labels.
- `optimal_k_analysis.png` — Elbow Method and Silhouette Score plots.
- `customer_segments_scatter.png` — Annual Income vs. Spending Score scatter plot by segment.
- `segment_characteristics_boxplots.png` — Distribution of age, income, and spending score across segments.

## How to Run
1. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn
