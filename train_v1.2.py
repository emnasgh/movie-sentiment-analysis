import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import os
import re
import time
from collections import Counter

print("🚀 Script is running...")
print("=" * 70)
print("🎬 TRAINING v2.0 - Better Accuracy Model")
print("=" * 70)

# Check PyTorch installation
print(f"\n💻 PyTorch version: {torch.__version__}")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"💻 Training device: {device}")
if device.type == 'cuda':
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
else:
    print(f"   Using CPU (training will be slower)")

# ============================================================================
# HYPERPARAMETERS
# ============================================================================
print("\n📊 Model Hyperparameters:")

VOCAB_SIZE = 10000      # Top 10k most common words
EMBEDDING_DIM = 128     # Word embedding dimension
HIDDEN_DIM = 256        # LSTM hidden state size
NUM_LAYERS = 2          # Number of LSTM layers
DROPOUT = 0.3           # Dropout probability
BATCH_SIZE = 64         # Batch size for training
NUM_EPOCHS = 8          # Training epochs
MAX_LEN = 200           # Maximum sequence length
LEARNING_RATE = 0.0008   # Learning rate for Adam optimizer

print(f"   Vocabulary size:    {VOCAB_SIZE:,}")
print(f"   Embedding dim:      {EMBEDDING_DIM}")
print(f"   Hidden dim:         {HIDDEN_DIM}")
print(f"   LSTM layers:        {NUM_LAYERS}")
print(f"   Dropout:            {DROPOUT}")
print(f"   Batch size:         {BATCH_SIZE}")
print(f"   Epochs:             {NUM_EPOCHS}")
print(f"   Max sequence len:   {MAX_LEN}")
print(f"   Learning rate:      {LEARNING_RATE}")

# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================
print("\n[1/7] 📥 Loading prepared data...")

try:
    train_df = pd.read_csv('data/processed/train.csv')
    val_df = pd.read_csv('data/processed/val.csv')
    test_df = pd.read_csv('data/processed/test.csv')
    
    print(f"   ✅ Train: {len(train_df):,} reviews")
    print(f"   ✅ Val:   {len(val_df):,} reviews")
    print(f"   ✅ Test:  {len(test_df):,} reviews")
except Exception as e:
    print(f"   ❌ ERROR: {e}")
    print("\n   Make sure you ran: python prepare_data.py")
    exit(1)

# ============================================================================
# STEP 2: TEXT PREPROCESSING
# ============================================================================
print("\n[2/7] 🔤 Building vocabulary from training data...")

def clean_text(text):
    """Clean and normalize text"""
    text = str(text).lower()
    text = re.sub(r'<br\s*/?>|<.*?>', ' ', text)  # Remove HTML tags
    text = re.sub(r'[^a-z\s]', '', text)  # Keep only letters and spaces
    text = re.sub(r'\s+', ' ', text).strip()  # Remove extra spaces
    return text

def build_vocab(texts, vocab_size):
    """Build vocabulary from text data"""
    print("   🔄 Tokenizing and counting words...")
    word_freq = Counter()
    
    for idx, text in enumerate(texts):
        if idx % 5000 == 0:
            print(f"      Processed {idx:,}/{len(texts):,} reviews...")
        words = clean_text(text).split()
        word_freq.update(words)
    
    # Get top words (reserve spots for PAD and UNK)
    most_common = word_freq.most_common(vocab_size - 2)
    
    # Create word to index mapping
    word2idx = {'<PAD>': 0, '<UNK>': 1}
    for idx, (word, freq) in enumerate(most_common, start=2):
        word2idx[word] = idx
    
    return word2idx, word_freq

# Build vocabulary
word2idx, word_freq = build_vocab(train_df['review'].values, VOCAB_SIZE)

print(f"   ✅ Vocabulary size: {len(word2idx):,} words")
print(f"   ✅ Total unique words in corpus: {len(word_freq):,}")
print(f"   ✅ Coverage: {len(word2idx)/len(word_freq)*100:.1f}% of unique words")

# Save vocabulary
os.makedirs('models', exist_ok=True)
with open('models/v2.0/vocabulary.pkl', 'wb') as f:
    pickle.dump(word2idx, f)
print(f"   ✅ Vocabulary saved to models/v2.0/vocabulary.pkl")

# Show some sample words
print(f"\n   Sample frequent words:")
sample_words = list(word2idx.keys())[2:12]  # Skip PAD and UNK
for word in sample_words:
    print(f"      '{word}': index {word2idx[word]}")

# ============================================================================
# STEP 3: CREATE PYTORCH DATASET
# ============================================================================
print("\n[3/7] 🔧 Creating PyTorch datasets...")

def text_to_sequence(text, word2idx, max_len):
    """Convert text to sequence of word indices"""
    words = clean_text(text).split()
    sequence = [word2idx.get(word, word2idx['<UNK>']) for word in words]
    
    # Pad or truncate to max_len
    if len(sequence) < max_len:
        sequence = sequence + [word2idx['<PAD>']] * (max_len - len(sequence))
    else:
        sequence = sequence[:max_len]
    
    return sequence

class SentimentDataset(Dataset):
    """PyTorch Dataset for sentiment analysis"""
    
    def __init__(self, dataframe, word2idx, max_len):
        self.reviews = dataframe['review'].values
        self.sentiments = dataframe['sentiment'].values
        self.word2idx = word2idx
        self.max_len = max_len
    
    def __len__(self):
        return len(self.reviews)
    
    def __getitem__(self, idx):
        review = self.reviews[idx]
        sentiment = self.sentiments[idx]
        
        # Convert to sequence
        sequence = text_to_sequence(review, self.word2idx, self.max_len)
        
        return {
            'sequence': torch.LongTensor(sequence),
            'label': torch.LongTensor([sentiment])
        }

# Create datasets
train_dataset = SentimentDataset(train_df, word2idx, MAX_LEN)
val_dataset = SentimentDataset(val_df, word2idx, MAX_LEN)
test_dataset = SentimentDataset(test_df, word2idx, MAX_LEN)

print(f"   ✅ Training dataset:   {len(train_dataset):,} samples")
print(f"   ✅ Validation dataset: {len(val_dataset):,} samples")
print(f"   ✅ Test dataset:       {len(test_dataset):,} samples")

# Create data loaders
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"\n   ✅ Training batches:   {len(train_loader):,}")
print(f"   ✅ Validation batches: {len(val_loader):,}")
print(f"   ✅ Test batches:       {len(test_loader):,}")

# ============================================================================
# STEP 4: DEFINE LSTM MODEL
# ============================================================================
print("\n[4/7] 🏗️  Building LSTM model architecture...")

class SentimentLSTM(nn.Module):
    """LSTM-based sentiment classifier"""
    
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, dropout):
        super(SentimentLSTM, self).__init__()
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # LSTM layer
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False
        )
        
        # Dropout layer
        self.dropout = nn.Dropout(dropout)
        
        # Fully connected output layer
        self.fc = nn.Linear(hidden_dim, 1)
        
        # Sigmoid activation for binary classification
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # x shape: (batch_size, seq_len)
        
        # Embedding: (batch_size, seq_len, embedding_dim)
        embedded = self.embedding(x)
        
        # LSTM: output shape (batch_size, seq_len, hidden_dim)
        lstm_out, (hidden, cell) = self.lstm(embedded)
        
        # Use the last hidden state
        # hidden shape: (num_layers, batch_size, hidden_dim)
        last_hidden = hidden[-1]  # Get last layer's hidden state
        
        # Dropout
        dropped = self.dropout(last_hidden)
        
        # Fully connected
        output = self.fc(dropped)
        
        # Sigmoid activation
        output = self.sigmoid(output)
        
        return output.squeeze()

# Initialize model
model = SentimentLSTM(
    vocab_size=len(word2idx),
    embedding_dim=EMBEDDING_DIM,
    hidden_dim=HIDDEN_DIM,
    num_layers=NUM_LAYERS,
    dropout=DROPOUT
)

model = model.to(device)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"   ✅ Model created successfully!")
print(f"   📊 Total parameters: {total_params:,}")
print(f"   📊 Trainable parameters: {trainable_params:,}")

print(f"\n   Model architecture:")
print(model)

# ============================================================================
# STEP 5: SETUP TRAINING
# ============================================================================
print("\n[5/7] ⚙️  Setting up training...")

# Loss function and optimizer
criterion = nn.BCELoss()  # Binary Cross Entropy for binary classification
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

print(f"   ✅ Loss function: Binary Cross Entropy")
print(f"   ✅ Optimizer: Adam (lr={LEARNING_RATE})")

# ============================================================================
# STEP 6: TRAINING LOOP
# ============================================================================
print("\n[6/7] 🚀 Training model...")
print("=" * 70)

training_history = {
    'train_loss': [],
    'train_acc': [],
    'val_loss': [],
    'val_acc': []
}

start_time = time.time()

for epoch in range(NUM_EPOCHS):
    epoch_start = time.time()
    
    # ==================== TRAINING ====================
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0
    
    print(f"\n📊 Epoch {epoch+1}/{NUM_EPOCHS}")
    print("-" * 70)
    
    for batch_idx, batch in enumerate(train_loader):
        sequences = batch['sequence'].to(device)
        labels = batch['label'].float().to(device).squeeze()
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(sequences)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        train_loss += loss.item()
        predictions = (outputs > 0.5).float()
        train_correct += (predictions == labels).sum().item()
        train_total += labels.size(0)
        
        # Print progress every 100 batches
        if (batch_idx + 1) % 100 == 0:
            batch_acc = train_correct / train_total * 100
            print(f"   Batch [{batch_idx+1}/{len(train_loader)}] | "
                  f"Loss: {train_loss/(batch_idx+1):.4f} | "
                  f"Acc: {batch_acc:.2f}%")
    
    train_loss = train_loss / len(train_loader)
    train_acc = train_correct / train_total * 100
    
    # ==================== VALIDATION ====================
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    
    with torch.no_grad():
        for batch in val_loader:
            sequences = batch['sequence'].to(device)
            labels = batch['label'].float().to(device).squeeze()
            
            outputs = model(sequences)
            loss = criterion(outputs, labels)
            
            val_loss += loss.item()
            predictions = (outputs > 0.5).float()
            val_correct += (predictions == labels).sum().item()
            val_total += labels.size(0)
    
    val_loss = val_loss / len(val_loader)
    val_acc = val_correct / val_total * 100
    
    # Save history
    training_history['train_loss'].append(train_loss)
    training_history['train_acc'].append(train_acc)
    training_history['val_loss'].append(val_loss)
    training_history['val_acc'].append(val_acc)
    
    epoch_time = time.time() - epoch_start
    
    # Print epoch summary
    print(f"\n   ✅ Epoch {epoch+1} Summary:")
    print(f"      Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
    print(f"      Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
    print(f"      Time: {epoch_time:.1f}s")
    
    # Save best model
    if epoch == 0 or val_acc > max(training_history['val_acc'][:-1]):
        torch.save(model.state_dict(), 'models/v2.0/best_model.pth')
        print(f"      💾 Best model saved!")

total_training_time = time.time() - start_time

print("\n" + "=" * 70)
print(f"✅ Training complete! Total time: {total_training_time/60:.1f} minutes")

# ============================================================================
# STEP 7: EVALUATE ON TEST SET
# ============================================================================
print("\n[7/7] 🎯 Evaluating on test set...")

# Load best model
model.load_state_dict(torch.load('models/v2.0/best_model.pth'))
model.eval()

test_predictions = []
test_labels = []

with torch.no_grad():
    for batch in test_loader:
        sequences = batch['sequence'].to(device)
        labels = batch['label'].squeeze()
        
        outputs = model(sequences)
        predictions = (outputs.cpu() > 0.5).long()
        
        test_predictions.extend(predictions.tolist())
        test_labels.extend(labels.tolist())

# Calculate metrics
test_acc = accuracy_score(test_labels, test_predictions)
conf_matrix = confusion_matrix(test_labels, test_predictions)

print(f"\n   ✅ Test Accuracy: {test_acc*100:.2f}%")

print(f"\n   Confusion Matrix:")
print(f"                 Predicted")
print(f"                 Neg    Pos")
print(f"      Actual Neg {conf_matrix[0,0]:5d}  {conf_matrix[0,1]:5d}")
print(f"      Actual Pos {conf_matrix[1,0]:5d}  {conf_matrix[1,1]:5d}")

print(f"\n   Detailed Classification Report:")
report = classification_report(test_labels, test_predictions, 
                               target_names=['Negative', 'Positive'])
print(report)

# Save training history
with open('models/v2.0/training_history.pkl', 'wb') as f:
    pickle.dump(training_history, f)

# Save model info
model_info = {
    'version': 'v2.0',
    'description': 'High-Accuracy LSTM (more epochs)',
    'vocab_size': len(word2idx),
    'embedding_dim': EMBEDDING_DIM,
    'hidden_dim': 256,
    'num_layers': 2,
    'dropout': 0.3,      # Different
    'max_len': MAX_LEN,
    'num_epochs': 8,     # Different
    'test_accuracy': test_acc,
}

with open('models/v2.0/model_info.pkl', 'wb') as f:
    pickle.dump(model_info, f)

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "=" * 70)
print("🎉 MODEL TRAINING COMPLETE!")
print("=" * 70)

print(f"\n📊 Final Results:")
print(f"   Best Validation Accuracy: {max(training_history['val_acc']):.2f}%")
print(f"   Test Accuracy:            {test_acc*100:.2f}%")
print(f"   Total Training Time:      {total_training_time/60:.1f} minutes")

print(f"\n💾 Saved Files:")
print(f"   ✅ models/v2.0/best_model.pth        - Trained model weights")
print(f"   ✅ models/v2.0/vocabulary.pkl        - Word vocabulary")
print(f"   ✅ models/v2.0/model_info.pkl        - Model configuration")
print(f"   ✅ models/v2.0/training_history.pkl  - Training metrics")

print(f"\n🎯 Next Steps:")
print(f"   1. Test your model with: python test_api.py")
print(f"   2. Create a demo API to show your professor")
print(f"   3. Deploy to production!")

print("\n" + "=" * 70)