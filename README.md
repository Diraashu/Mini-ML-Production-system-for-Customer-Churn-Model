Business Problem
Telecommunication companies experience significant revenue loss due to customer churn. Since acquiring a new customer cost substantially more than retaining an existing one, proactively identifying customers who are likely to leave enables targeted retention campaigns and improves customer lifetime value.
Machine Learning Objective
Develop a production-ready binary classification model that predicts the probability of customer churn using customer demographic, account, and service usage information.
Prediction
The model predicts the probability that a customer will churn in the near future.
Consumers of Prediction
•	Customer Retention Team 
•	CRM Dashboard 
•	Customer Service Agents 
•	Marketing Team 
Business Actions
•	Prioritize high-risk customers 
•	Offer discounts 
•	Upgrade plans 
•	Improve customer experience
Evaluation Metrics
Primary Metric
•	ROC-AUC- Measures how well the model ranks customers from low to high churn risk. This matters because the retention team has limited budget and will act on the top-N riskiest customers, so ranking quality matters more than raw correctness.
Secondary metric: 
Accuracy — an easy-to-communicate sanity check. However, only ~27% of customers in this dataset churn, so accuracy alone is misleading: a useless model that predicts "no one churns" would still score ~73% accuracy. This class imbalance is why ROC-AUC is primary.


