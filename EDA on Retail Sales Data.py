#Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#Load the Dataset
df = pd.read_csv("retail_sales_dataset.csv")

#Understand the Dataset Structure
df.head()
df.tail()
df.info()
df.shape

#Data Cleaning
df.isnull().sum()
df['Date'] = pd.to_datetime(df['Date'])

#Descriptive Statistics
df.describe()

df.mean(numeric_only=True)
df.median(numeric_only=True)
df.mode()
df.std(numeric_only=True)

df['Month'] = df['Date'].dt.month
df['Year'] = df['Date'].dt.year

#Time Series Analysis (Sales Trend Over Time)
sales_over_time = df.groupby('Date')['Total Amount'].sum()

#Line Plot
plt.figure()
sales_over_time.plot()
plt.title("Sales Trend Over Time")
plt.xlabel("Date")
plt.ylabel("Total Sales")
plt.show()

#Customer Demographics Analysis
#Gender Distribution
df['Gender'].value_counts()

#Bar Chart – Gender vs Sales
plt.figure()
df.groupby('Gender')['Total Amount'].sum().plot(kind='bar')
plt.title("Total Sales by Gender")
plt.ylabel("Sales")
plt.show()

#Age Distribution
plt.figure()
plt.hist(df['Age'], bins=10)
plt.title("Age Distribution of Customers")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.show()

#Product Analysis
df['Product Category'].value_counts()

#Sales by Product Category
plt.figure()
df.groupby('Product Category')['Total Amount'].sum().plot(kind='bar')
plt.title("Sales by Product Category")
plt.ylabel("Total Sales")
plt.show()

#Purchasing Behavior Analysis
plt.figure()
plt.scatter(df['Quantity'], df['Total Amount'])
plt.xlabel("Quantity")
plt.ylabel("Total Amount")
plt.title("Quantity vs Total Amount")
plt.show()

#Correlation Analysis (Heatmap)
plt.figure()
sns.heatmap(df[['Age','Quantity','Price per Unit','Total Amount']].corr(),
            annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

#Recommendations (Based on EDA)
print("1. Increase inventory for high-demand categories like Clothing"
"2. Target middle-aged customers with loyalty programs"
"3. Use time-based promotions during high-sales periods"
"4. Promote premium products with bundled offers")