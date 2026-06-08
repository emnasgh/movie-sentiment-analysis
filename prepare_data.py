import pandas as pd
import numpy as np
import os
import glob
from sklearn.model_selection import train_test_split
import re
import time

print("=" * 70)
print("🎬 MOVIE SENTIMENT DATA PREPARATION - FULL 50K DATASET")
print("=" * 70)

start_time = time.time()

# ============================================================================
# STEP 1: AUTO-DETECT DATASET FILE
# ============================================================================
print("\n[1/7] 🔍 Searching for dataset file...")

dataset_files = glob.glob('data/*.csv')

if not dataset_files:
    print("\n❌ ERROR: No CSV files found in data/ folder!")
    print("\n📝 Instructions:")
    print("   1. Download 'IMDB Dataset.csv' from Kaggle")
    print("   2. Place it in the 'data/' folder")
    print("   3. Make sure Excel is CLOSED")
    print("   4. Run this script again")
    exit(1)

dataset_path = dataset_files[0]
print(f"   ✅ Found: {os.path.basename(dataset_path)}")
print(f"   📍 Full path: {os.path.abspath(dataset_path)}")

# Check file size
file_size_mb = os.path.getsize(dataset_path) / (1024 * 1024)
print(f"   📊 File size: {file_size_mb:.2f} MB")

# Check if file is locked (Excel open)
try:
    with open(dataset_path, 'r', encoding='utf-8') as test_file:
        test_file.readline()
    print(f"   ✅ File is accessible (not locked)")
except PermissionError:
    print(f"\n   ❌ ERROR: File is locked!")
    print(f"   This usually means Excel has it open.")
    print(f"   Please close Excel completely and run again.")
    exit(1)

# ============================================================================
# STEP 2: LOAD DATASET
# ============================================================================
print("\n[2/7] 📥 Loading full dataset...")
print("   ⏳ This will take 30-90 seconds for 50K reviews...")
print("   (Don't worry if it seems slow - it's loading a lot of data)")

try:
    # Read header first to confirm structure
    df_header = pd.read_csv(dataset_path, nrows=1)
    print(f"   ✅ Detected columns: {list(df_header.columns)}")
    
    # Now load the full dataset
    print(f"   🔄 Loading all rows... please wait...")
    df = pd.read_csv(dataset_path, encoding='utf-8')
    
    print(f"   ✅ Loaded successfully!")
    print(f"   📊 Total reviews: {len(df):,}")
    
except Exception as e:
    print(f"\n❌ ERROR loading dataset: {e}")
    print("\n🔧 Troubleshooting:")
    print("   1. Make sure file is not corrupted - re-download if needed")
    print("   2. Ensure Excel is completely closed")
    print("   3. Check you have enough RAM (need ~500MB free)")
    print("   4. Try restarting your computer")
    exit(1)

# ============================================================================
# STEP 3: INSPECT DATA STRUCTURE
# ============================================================================
print("\n[3/7] 🔍 Inspecting dataset structure...")

print(f"\n   Dataset shape: {df.shape}")
print(f"   Column names: {list(df.columns)}")
print(f"   Data types:\n{df.dtypes}")

# Show first 3 reviews (truncated)
print(f"\n   Sample reviews:")
for idx in range(min(3, len(df))):
    review = df.iloc[idx]['review']
    sentiment = df.iloc[idx]['sentiment']
    preview = review[:80] + "..." if len(review) > 80 else review
    print(f"      [{idx+1}] {sentiment}: {preview}")

# Detect column names (handle different naming conventions)
review_col = None
sentiment_col = None

for col in df.columns:
    col_lower = col.lower()
    if 'review' in col_lower:
        review_col = col
    if 'sentiment' in col_lower or 'label' in col_lower:
        sentiment_col = col

if not review_col or not sentiment_col:
    print(f"\n❌ ERROR: Could not detect required columns!")
    print(f"   Available columns: {list(df.columns)}")
    print(f"   Expected: columns containing 'review' and 'sentiment'")
    exit(1)

print(f"\n   ✅ Review column: '{review_col}'")
print(f"   ✅ Sentiment column: '{sentiment_col}'")

# Standardize column names
df = df.rename(columns={review_col: 'review', sentiment_col: 'sentiment'})

# ============================================================================
# STEP 4: DATA CLEANING & VALIDATION
# ============================================================================
print("\n[4/7] 🧹 Cleaning and validating data...")

# Check for missing values
print(f"\n   Checking for missing values...")
missing = df.isnull().sum()
print(f"      Review column: {missing['review']} missing")
print(f"      Sentiment column: {missing['sentiment']} missing")

# Remove rows with missing values
initial_count = len(df)
df = df.dropna()
removed = initial_count - len(df)
if removed > 0:
    print(f"   ✅ Removed {removed} rows with missing values")
else:
    print(f"   ✅ No missing values found")

# Check sentiment distribution
print(f"\n   Sentiment distribution:")
sentiment_counts = df['sentiment'].value_counts()
for sentiment, count in sentiment_counts.items():
    percentage = (count / len(df)) * 100
    print(f"      {sentiment}: {count:,} ({percentage:.1f}%)")

# Convert sentiment to binary (0=negative, 1=positive)
print(f"\n   🔄 Converting sentiment to binary labels...")
sentiment_mapping = {
    'positive': 1,
    'negative': 0,
    'pos': 1,
    'neg': 0,
    1: 1,
    0: 0
}

df['sentiment'] = df['sentiment'].map(lambda x: sentiment_mapping.get(str(x).lower(), x))

# Verify all sentiments are now 0 or 1
unique_sentiments = df['sentiment'].unique()
print(f"   ✅ Unique sentiment values: {sorted(unique_sentiments)}")

if not all(s in [0, 1] for s in unique_sentiments):
    print(f"   ⚠️  WARNING: Unexpected sentiment values found!")
    print(f"   Keeping only reviews with sentiment 0 or 1...")
    df = df[df['sentiment'].isin([0, 1])]

# Calculate review statistics
print(f"\n   📊 Review length statistics:")
df['review_length'] = df['review'].apply(lambda x: len(str(x).split()))
print(f"      Average words: {df['review_length'].mean():.0f}")
print(f"      Median words: {df['review_length'].median():.0f}")
print(f"      Min words: {df['review_length'].min()}")
print(f"      Max words: {df['review_length'].max()}")

# Remove review_length column (not needed for training)
df = df.drop('review_length', axis=1)

# ============================================================================
# STEP 5: CREATE TRAIN/VALIDATION/TEST SPLITS
# ============================================================================
print("\n[5/7] ✂️  Splitting data into train/val/test sets...")
print("   📊 Split ratio: 80% train, 10% validation, 10% test")

# First split: 80% train, 20% temp
train_df, temp_df = train_test_split(
    df, 
    test_size=0.2, 
    random_state=42, 
    stratify=df['sentiment']
)

# Second split: split temp into 50% val, 50% test (10% each of original)
val_df, test_df = train_test_split(
    temp_df, 
    test_size=0.5, 
    random_state=42, 
    stratify=temp_df['sentiment']
)

print(f"\n   ✅ Split complete!")
print(f"      Training set:   {len(train_df):>6,} reviews ({len(train_df)/len(df)*100:.1f}%)")
print(f"      Validation set: {len(val_df):>6,} reviews ({len(val_df)/len(df)*100:.1f}%)")
print(f"      Test set:       {len(test_df):>6,} reviews ({len(test_df)/len(df)*100:.1f}%)")

# Verify sentiment distribution in each split
print(f"\n   Verifying balanced sentiment distribution:")

for name, dataset in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
    sentiment_dist = dataset['sentiment'].value_counts()
    neg_pct = (sentiment_dist[0] / len(dataset)) * 100
    pos_pct = (sentiment_dist[1] / len(dataset)) * 100
    print(f"      {name:5s}: Negative={sentiment_dist[0]:,} ({neg_pct:.1f}%), "
          f"Positive={sentiment_dist[1]:,} ({pos_pct:.1f}%)")

# ============================================================================
# STEP 6: SAVE PROCESSED DATA
# ============================================================================
print("\n[6/7] 💾 Saving processed datasets...")

# Create processed data directory
processed_dir = 'data/processed'
os.makedirs(processed_dir, exist_ok=True)

# Save as CSV files
print(f"   🔄 Writing train.csv...")
train_df.to_csv(f'{processed_dir}/train.csv', index=False)

print(f"   🔄 Writing val.csv...")
val_df.to_csv(f'{processed_dir}/val.csv', index=False)

print(f"   🔄 Writing test.csv...")
test_df.to_csv(f'{processed_dir}/test.csv', index=False)

print(f"\n   ✅ All files saved successfully!")
print(f"      📁 {processed_dir}/train.csv")
print(f"      📁 {processed_dir}/val.csv")
print(f"      📁 {processed_dir}/test.csv")

# ============================================================================
# STEP 7: CREATE METADATA FILE
# ============================================================================
print("\n[7/7] 📝 Creating metadata file...")

metadata = {
    'dataset_name': 'IMDB Movie Reviews',
    'total_reviews': len(df),
    'train_size': len(train_df),
    'val_size': len(val_df),
    'test_size': len(test_df),
    'train_ratio': len(train_df) / len(df),
    'val_ratio': len(val_df) / len(df),
    'test_ratio': len(test_df) / len(df),
    'sentiment_distribution': df['sentiment'].value_counts().to_dict(),
    'columns': list(df.columns),
}

# Save metadata as text file
with open(f'{processed_dir}/metadata.txt', 'w') as f:
    f.write("IMDB Dataset - Processing Metadata\n")
    f.write("=" * 50 + "\n\n")
    for key, value in metadata.items():
        f.write(f"{key}: {value}\n")

print(f"   ✅ Metadata saved to {processed_dir}/metadata.txt")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
elapsed_time = time.time() - start_time

print("\n" + "=" * 70)
print("✅ DATA PREPARATION COMPLETE!")
print("=" * 70)

print(f"\n📊 Final Summary:")
print(f"   Original dataset:  {len(df):>7,} reviews")
print(f"   Training set:      {len(train_df):>7,} reviews ({len(train_df)/len(df)*100:.1f}%)")
print(f"   Validation set:    {len(val_df):>7,} reviews ({len(val_df)/len(df)*100:.1f}%)")
print(f"   Test set:          {len(test_df):>7,} reviews ({len(test_df)/len(df)*100:.1f}%)")

print(f"\n⏱️  Processing time: {elapsed_time:.1f} seconds ({elapsed_time/60:.1f} minutes)")

print(f"\n🎯 Next Steps:")
print(f"   1. ✅ Data is ready in data/processed/")
print(f"   2. 🚀 Run: python train_model.py")
print(f"   3. 📊 Train your deep learning model on {len(train_df):,} reviews")

print("\n💡 Deep Learning Model Details (for your teacher):")
print(f"   • Dataset: IMDB 50K Movie Reviews")
print(f"   • Training samples: {len(train_df):,}")
print(f"   • Balanced classes: 50% positive, 50% negative")
print(f"   • Ready for LSTM/Transformer architecture")
print(f"   • Suitable for demonstrating gradient descent & backpropagation")

print("\n" + "=" * 70)