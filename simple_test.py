import sys
sys.path.insert(0, 'src')

print("Testing Bug Fixes...")

# Test 1: freeze_layers validation
from model import ChineseTextClassifier
try:
    m = ChineseTextClassifier(freeze_layers=-1)
    print("TEST 1: FAIL - negative value should raise error")
except ValueError:
    print("TEST 1: PASS - negative value raises ValueError")

# Test 2: freeze_layers=0 should be trainable
m0 = ChineseTextClassifier(freeze_layers=0)
if next(m0.bert.embeddings.parameters()).requires_grad:
    print("TEST 2: PASS - embedding trainable when freeze_layers=0")
else:
    print("TEST 2: FAIL - embedding should be trainable when freeze_layers=0")

# Test 3: freeze_layers=6 should be frozen
m6 = ChineseTextClassifier(freeze_layers=6)
if not next(m6.bert.embeddings.parameters()).requires_grad:
    print("TEST 3: PASS - embedding frozen when freeze_layers=6")
else:
    print("TEST 3: FAIL - embedding should be frozen when freeze_layers=6")

# Test 4: predict input validation
from predict import predict
import torch

class MockModel:
    def eval(self): pass
    def to(self, d): return self
    def __call__(self, x, y, z=None): return torch.randn(x.shape[0], 5)

class MockTokenizer:
    def __call__(self, text, **kw):
        bs = 1 if isinstance(text, str) else len(text)
        ml = kw.get('max_length', 128)
        return {'input_ids': torch.randint(0, 1000, (bs, ml)), 
                'attention_mask': torch.ones(bs, ml),
                'token_type_ids': torch.zeros(bs, ml)}

model = MockModel()
tokenizer = MockTokenizer()
id2label = {0:'体育', 1:'财经', 2:'科技', 3:'娱乐', 4:'教育'}
device = torch.device('cpu')

# Test empty string
try:
    predict('', model, tokenizer, id2label, device)
    print("TEST 4: FAIL - empty string should raise error")
except ValueError:
    print("TEST 4: PASS - empty string raises ValueError")

# Test None
try:
    predict(None, model, tokenizer, id2label, device)
    print("TEST 5: FAIL - None should raise error")
except ValueError:
    print("TEST 5: PASS - None raises ValueError")

# Test valid input
try:
    label, conf, probs = predict('测试', model, tokenizer, id2label, device)
    print(f"TEST 6: PASS - valid input works (pred: {label})")
except:
    print("TEST 6: FAIL - valid input should work")

# Test 7: DataLoader None safety
from dataset import create_dataloaders, ChineseTextDataset
val_dataset = ChineseTextDataset(['a','b','c'], [0,1,2], MockTokenizer(), 32)
train_loader, val_loader = create_dataloaders(None, val_dataset, 2)
if train_loader is None:
    print("TEST 7: PASS - None train_dataset returns None loader")
else:
    print("TEST 7: FAIL - should return None for None train_dataset")
    
if val_loader is not None:
    print("TEST 8: PASS - val_loader created successfully")
else:
    print("TEST 8: FAIL - val_loader should not be None")

print("\n=== All tests completed! ===")
