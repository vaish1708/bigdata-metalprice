# spark_process.py

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from pyspark.sql import SparkSession
from pyspark.sql.functions import expr

os.makedirs("processed", exist_ok=True)
os.makedirs("npy", exist_ok=True)

metals = ["silver", "gold", "copper", "platinum", "palladium"]
lookback = 60

spark = SparkSession.builder.appName("MetalsProcessing").getOrCreate()

print("Spark session started")

for metal in metals:

    print(f"\nProcessing data/{metal}_prices.csv")

    spark_df = spark.read.csv(
        f"data/{metal}_prices.csv",
        header=True,
        inferSchema=False
    )

    # Use try_cast instead of cast
    spark_df = spark_df.select(
        "Date",
        expr("try_cast(Close as double)").alias("Close")
    )

    # Remove invalid rows
    spark_df = spark_df.filter("Close IS NOT NULL")

    # Convert to pandas
    df = spark_df.toPandas()

    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date")

    print(f"{metal} cleaned rows:", len(df))

    # Scale data
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[['Close']])

    # Create LSTM sequences
    X, y = [], []

    for i in range(lookback, len(scaled)):
        X.append(scaled[i-lookback:i])
        y.append(scaled[i])

    X = np.array(X)
    y = np.array(y)

    # Save files
    np.save(f"npy/{metal}_X.npy", X)
    np.save(f"npy/{metal}_y.npy", y)
    np.save(f"npy/{metal}_scaled.npy", scaled)

    df.to_csv(f"processed/{metal}_processed.csv", index=False)

    print(f"{metal} processing complete")

spark.stop()

print("\nAll metals processed successfully")
