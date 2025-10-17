# =========================
# LLM Data Preparation Pipeline - Combined Script
# =========================

# Step 1: Load Dataset
import pandas as pd
import re
import os

print("=== Step 1: Loading Dataset ===")
df = pd.read_csv("IMDB_Dataset.csv")  # Make sure the CSV is in the same folder
print("Original dataset preview:")
print(df.head())

# Step 2: Data Cleaning
print("\n=== Step 2: Cleaning Data ===")
df = df.dropna(subset=['review'])  # Remove rows with missing text
df['clean_text'] = df['review'].apply(lambda x: re.sub(r'[^\w\s]', '', x.lower()))
print("Cleaned dataset preview:")
print(df[['review', 'clean_text']].head())

# Step 3: Feature Engineering
print("\n=== Step 3: Feature Engineering ===")
df['word_count'] = df['clean_text'].apply(lambda x: len(x.split()))
print("Dataset with word count:")
print(df.head())

# Step 4: Save Cleaned Dataset
print("\n=== Step 4: Saving Cleaned Dataset ===")
df.to_csv("cleaned_IMDB.csv", index=False)
print("Cleaned dataset saved as cleaned_IMDB.csv!")

# Step 5 (Optional): AWS S3 Upload
# Uncomment and set your S3 bucket name if you have AWS credentials configured
# import boto3
# s3 = boto3.client('s3')
# s3.upload_file('cleaned_IMDB.csv', 'your-bucket-name', 'cleaned_IMDB.csv')
# print("Uploaded cleaned_IMDB.csv to S3!")

# Step 6 (Optional): PySpark Version
if os.environ.get("ENABLE_SPARK", "0") == "1":
    try:
        print("\n=== Step 6: PySpark Version (Optional) ===")
        from pyspark.sql import SparkSession
        from pyspark.sql.functions import lower, regexp_replace, length

        spark = SparkSession.builder.appName("LLM_Data_Prep").getOrCreate()

        df_spark = spark.read.csv("IMDB_Dataset.csv", header=True)
        df_clean = df_spark.dropna(subset=['review'])
        df_clean = df_clean.withColumn("clean_text", lower(regexp_replace("review", r"[^a-zA-Z0-9\s]", "")))
        df_clean = df_clean.withColumn("word_count", length("clean_text"))

        print("PySpark cleaned dataset preview:")
        df_clean.show(5)

        df_clean.write.csv("cleaned_IMDB_spark.csv", header=True, mode="overwrite")
        print("Cleaned dataset saved as cleaned_IMDB_spark.csv using PySpark!")
    except ImportError:
        print("PySpark not installed. Skipping PySpark version.")
    except Exception as e:
        print(f"PySpark step skipped due to error: {e}")
else:
    print("Skipping PySpark step. Set ENABLE_SPARK=1 to enable.")
