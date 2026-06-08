from transformers import AutoTokenizer, AutoModelForSequenceClassification

print("=" * 50)
print("🧠 UNDERSTANDING DISTILBERT MODEL")
print("=" * 50)

# Load pre-trained model
model_name = "distilbert-base-uncased"
print(f"\n📥 Loading {model_name}...")

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2  # Binary classification: positive/negative
)

print("✅ Model loaded!")

# Model architecture
print("\n" + "=" * 50)
print("🏗️  MODEL ARCHITECTURE:")
print("=" * 50)
print(model)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"\n📊 MODEL SIZE:")
print(f"   Total parameters: {total_params:,}")
print(f"   Trainable parameters: {trainable_params:,}")
print(f"   Model size: ~{total_params * 4 / (1024**2):.1f} MB")

# Test tokenizer
print("\n" + "=" * 50)
print("🔤 TOKENIZER TEST:")
print("=" * 50)

sample_text = "This movie was absolutely fantastic! I loved every minute."
print(f"Input text: {sample_text}")

tokens = tokenizer(sample_text, return_tensors="pt")
print(f"\nTokenized output:")
print(f"   Input IDs shape: {tokens['input_ids'].shape}")
print(f"   Attention mask shape: {tokens['attention_mask'].shape}")
print(f"\nActual tokens: {tokenizer.convert_ids_to_tokens(tokens['input_ids'][0])}")

print("\n" + "=" * 50)
print("✅ MODEL READY FOR TRAINING!")
print("=" * 50)