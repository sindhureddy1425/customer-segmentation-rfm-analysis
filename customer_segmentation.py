
# Customer Segmentation using RFM with Labels

import pandas as pd
from datetime import datetime

df = pd.read_csv("customer_data.csv")
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

snapshot_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)

rfm = df.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (snapshot_date - x.max()).days,
    'InvoiceNo': 'count',
    'TotalAmount': 'sum'
})

rfm.columns = ['Recency', 'Frequency', 'Monetary']

# RFM Scoring
rfm['R_Score'] = pd.qcut(rfm['Recency'], 4, labels=[4,3,2,1])
rfm['F_Score'] = pd.qcut(rfm['Frequency'], 4, labels=[1,2,3,4])
rfm['M_Score'] = pd.qcut(rfm['Monetary'], 4, labels=[1,2,3,4])

rfm['RFM_Score'] = rfm[['R_Score','F_Score','M_Score']].astype(int).sum(axis=1)

def segment_customer(score):
    if score >= 10:
        return "High Value Customers"
    elif score >= 7:
        return "Loyal Customers"
    elif score >= 5:
        return "At Risk Customers"
    else:
        return "Low Value Customers"

rfm['Customer_Segment'] = rfm['RFM_Score'].apply(segment_customer)

print(rfm.head())
