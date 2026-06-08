import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import glob

# Set style for pretty graphs
sns.set_style("whitegrid")

print("=" * 50)
print("📊 EXPLORING IMDB MOVIE REVIEWS DATASET")
print("=" * 50)

# Auto-detect dataset file
dataset_files = glob.glob('data/IMDB*')
if not dataset_files:
    print("\n❌ ERROR: No IMDB dataset found in data/ folder!")
    print("   Please download from Kaggle and place in data/ folder")
    exit()

dataset_path = dataset_files[0]
print(f"\n🔍 Found dataset: {dataset_path}")

# Load dataset
print("🔄 Loading dataset...")
try:
    df = pd.read_csv(dataset_path)
except Exception as e:
    print(f"\n❌ ERROR loading dataset: {e}")
    print("\nTry these fixes:")
    print("1. Make sure the file is a CSV (not Excel)")
    print("2. Check if file is corrupted - re-download from Kaggle")
    exit()

# Rest of your code...
print(f"\n✅ Dataset loaded successfully!")
print(f"📦 Total reviews: {len(df):,}")
print(f"📋 Columns: {df.columns.tolist()}")
print(f"💾 Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

# First few rows
print("\n" + "=" * 50)
print("🔍 SAMPLE REVIEWS:")
print("=" * 50)
for i in range(3):
    print(f"\nReview {i+1}:")
    print(f"Text: {df.iloc[i]['review'][:200]}...")
    print(f"Sentiment: {df.iloc[i]['sentiment']}")

# Sentiment distribution
print("\n" + "=" * 50)
print("📊 SENTIMENT DISTRIBUTION:")
print("=" * 50)
sentiment_counts = df['sentiment'].value_counts()
print(sentiment_counts)
print(f"\nPositive: {sentiment_counts['positive']:,} ({sentiment_counts['positive']/len(df)*100:.1f}%)")
print(f"Negative: {sentiment_counts['negative']:,} ({sentiment_counts['negative']/len(df)*100:.1f}%)")

# Check for missing values
print("\n" + "=" * 50)
print("🔍 DATA QUALITY CHECK:")
print("=" * 50)
missing = df.isnull().sum()
print(f"Missing values:\n{missing}")
if missing.sum() == 0:
    print("✅ No missing values - dataset is clean!")

# Review length statistics
df['review_length'] = df['review'].str.len()
df['word_count'] = df['review'].str.split().str.len()

print("\n" + "=" * 50)
print("📏 REVIEW LENGTH STATISTICS:")
print("=" * 50)
print(f"Average characters: {df['review_length'].mean():.0f}")
print(f"Average words: {df['word_count'].mean():.0f}")
print(f"Shortest review: {df['review_length'].min()} characters")
print(f"Longest review: {df['review_length'].max()} characters")

# Create visualizations
print("\n📈 Creating visualizations...")

# Figure 1: Sentiment Distribution
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
sentiment_counts.plot(kind='bar', color=['#2ecc71', '#e74c3c'])
plt.title('Sentiment Distribution', fontsize=14, fontweight='bold')
plt.xlabel('Sentiment')
plt.ylabel('Count')
plt.xticks(rotation=0)

# Figure 2: Review Length Distribution
plt.subplot(1, 2, 2)
df.groupby('sentiment')['word_count'].mean().plot(kind='bar', color=['#3498db', '#e67e22'])
plt.title('Average Review Length by Sentiment', fontsize=14, fontweight='bold')
plt.xlabel('Sentiment')
plt.ylabel('Average Word Count')
plt.xticks(rotation=0)

plt.tight_layout()
plt.savefig('data/dataset_exploration.png', dpi=300, bbox_inches='tight')
print("✅ Visualization saved to: data/dataset_exploration.png")

print("\n" + "=" * 50)
print("✅ DATA EXPLORATION COMPLETE!")
print("=" * 50)