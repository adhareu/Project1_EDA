import pandas as pd
import matplotlib.pyplot as plt

# Load the dataset
df = pd.read_csv("data/superstore.csv")

# Basic info
#print("DATASET SHAPE:", df.shape)
#print("\nDATASET INFO:")
#print(df.info())

print("\n------------------\n")

# Check missing values per column
#print("MISSING VALUES PER COLUMN:")
#print(df.isnull().sum())

# Fill missing Postal Code with 'Unknown'
df["Postal Code"] = df["Postal Code"].fillna("Unknown")



# Convert date columns to datetime
df["Order Date"] = pd.to_datetime(df["Order Date"])
df["Ship Date"] = pd.to_datetime(df["Ship Date"])




# ---- FEATURE ENGINEERING ----

# Extract year from Order Date
df["Order Year"] = df["Order Date"].dt.year

# Extract month from Order Date
df["Order Month"] = df["Order Date"].dt.month

# Calculate delivery time in days
df["Delivery Days"] = (df["Ship Date"] - df["Order Date"]).dt.days

# Show new columns
print(df[["Order Date", "Ship Date", "Order Year", "Order Month", "Delivery Days"]].head())

# ---- ANALYSIS: Total Sales by Year ----

sales_by_year = df.groupby("Order Year")["Sales"].sum()

print("TOTAL SALES BY YEAR:")
print(sales_by_year)


# ---- PLOT ----
plt.figure(figsize=(8,5))
plt.plot(sales_by_year.index, sales_by_year.values)
plt.title("Total Sales by Year")
plt.xlabel("Year")
plt.ylabel("Total Sales")
plt.show()

# ---- ANALYSIS: Sales by Category ----
sales_by_category = df.groupby("Category")["Sales"].sum()

print("TOTAL SALES BY CATEGORY:")
print(sales_by_category)

# ---- PLOT ----
plt.figure(figsize=(7,5))
plt.bar(sales_by_category.index, sales_by_category.values)
plt.title("Total Sales by Category")
plt.xlabel("Category")
plt.ylabel("Total Sales")
plt.show()

# ---- PROFIT ANALYSIS ----
profit_by_category = df.groupby("Category")["Profit"].sum()

print("TOTAL PROFIT BY CATEGORY:")
print(profit_by_category)

# ---- PLOT ----
plt.figure(figsize=(7,5))
plt.bar(profit_by_category.index, profit_by_category.values)
plt.title("Total Profit by Category")
plt.xlabel("Category")
plt.ylabel("Total Profit")
plt.show()

# ---- REGION PROFIT ANALYSIS ----
profit_by_region = df.groupby("Region")["Profit"].sum()

print("TOTAL PROFIT BY REGION:")
print(profit_by_region)

# ---- PLOT ----
plt.figure(figsize=(7,5))
plt.bar(profit_by_region.index, profit_by_region.values)
plt.axhline(0)  # draw zero-profit line
plt.title("Total Profit by Region")
plt.xlabel("Region")
plt.ylabel("Total Profit")
plt.show()

# ---- DELIVERY TIME ANALYSIS ----
print("DELIVERY DAYS SUMMARY:")
print(df["Delivery Days"].describe())

# ---- PLOT ----
plt.figure(figsize=(7,5))
plt.hist(df["Delivery Days"])
plt.title("Distribution of Delivery Days")
plt.xlabel("Delivery Days")
plt.ylabel("Number of Orders")
plt.show()

# ---- CORRELATION ANALYSIS ----
correlation = df["Delivery Days"].corr(df["Profit"])

print("Correlation between Delivery Days and Profit:", correlation)

# ---- SCATTER PLOT ----
plt.figure(figsize=(7,5))
plt.scatter(df["Delivery Days"], df["Profit"])
plt.title("Delivery Days vs Profit")
plt.xlabel("Delivery Days")
plt.ylabel("Profit")
plt.show()