import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

# 모델 정의
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 10),
        )

    def forward(self, x):
        return self.net(x)

# 시드는 42로 고정했습니다.
seed = 42
torch.manual_seed(seed)

# 데이터셋 준비
digits = load_digits()
X = (digits.images / 16.0).reshape(-1, 64) # 픽셀 값을 16으로 나누고 한 장을 길이 64의 벡터로 펼친다.
y = digits.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, train_size=1280, stratify=y, random_state=42 # 공통 설정값
)

train_dataset = TensorDataset(
    torch.tensor(X_train, dtype=torch.float32),
    torch.tensor(y_train, dtype=torch.long),
)
test_dataset = TensorDataset(
    torch.tensor(X_test, dtype=torch.float32),
    torch.tensor(y_test, dtype=torch.long),
)

# 배치 분할
# loader_32: A 학습용
# loader_8: B, C 학습용
# test_loader: 공통 테스트 평가용
loader_32 = DataLoader(train_dataset, batch_size=32, shuffle=False)
loader_8 = DataLoader(train_dataset, batch_size=8, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# 기본 모델
base_model = Net()

# 초기 가중치 저장
init_state = {}
for k, v in base_model.state_dict().items():
    init_state[k] = v.clone()

criterion = nn.CrossEntropyLoss(reduction="mean")
epochs = 5

# A: 32장 평균 손실로 1회 갱신
model_A = Net()
model_A.load_state_dict(init_state) # 같은 초기 가중치(init_state)로 초기화
optimizer_A = torch.optim.SGD(model_A.parameters(), lr=0.1, momentum=0.0)

steps_A = 0 # optimizer.step() 실행 횟수
samples_A = 0 # 처리한 샘플 수 기록용
W_A = None

for epoch in range(epochs):
    model_A.train()
    for x_batch, y_batch in loader_32:
        optimizer_A.zero_grad()
        outputs = model_A(x_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer_A.step()
        steps_A += 1
        samples_A += x_batch.size(0)

        if W_A is None and samples_A == 32:
            W_A = model_A.net[0].weight.detach().clone() # A의 첫 32장을 다 처리한 순간의 첫 번째 선형 층 가중치

model_A.eval()
correct_A = 0
total_A = 0
with torch.no_grad():
    for x_batch, y_batch in test_loader:
        preds = model_A(x_batch).argmax(dim=1)
        correct_A += (preds == y_batch).sum().item()
        total_A += y_batch.size(0)
acc_A = correct_A / total_A

# B: 8장 평균 손실로 매번 갱신
model_B = Net()
model_B.load_state_dict(init_state) # 같은 초기 가중치(init_state)로 초기화
optimizer_B = torch.optim.SGD(model_B.parameters(), lr=0.1, momentum=0.0)

steps_B = 0
samples_B = 0
W_B = None

for epoch in range(epochs):
    model_B.train()
    for x_batch, y_batch in loader_8:
        optimizer_B.zero_grad()
        outputs = model_B(x_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer_B.step()
        steps_B += 1
        samples_B += x_batch.size(0)

        if W_B is None and samples_B == 32:
            W_B = model_B.net[0].weight.detach().clone() # B의 첫 32장을 다 처리한 순간의 첫 번째 선형 층 가중치

model_B.eval()
correct_B = 0
total_B = 0
with torch.no_grad():
    for x_batch, y_batch in test_loader:
        preds = model_B(x_batch).argmax(dim=1)
        correct_B += (preds == y_batch).sum().item()
        total_B += y_batch.size(0)
acc_B = correct_B / total_B

# C: 8장씩 4번 기울기 누적 후 1회 갱신
model_C = Net()
model_C.load_state_dict(init_state) # 같은 초기 가중치(init_state)로 초기화
optimizer_C = torch.optim.SGD(model_C.parameters(), lr=0.1, momentum=0.0)

steps_C = 0
samples_C = 0
W_C = None
accum_steps = 4

for epoch in range(epochs):
    model_C.train()
    optimizer_C.zero_grad()
    for batch_idx, (x_batch, y_batch) in enumerate(loader_8):
        outputs = model_C(x_batch)
        loss = criterion(outputs, y_batch) / accum_steps
        loss.backward()
        samples_C += x_batch.size(0)

        if (batch_idx + 1) % accum_steps == 0:
            optimizer_C.step()
            optimizer_C.zero_grad()
            steps_C += 1

            if W_C is None and samples_C == 32:
                W_C = model_C.net[0].weight.detach().clone() # C의 첫 32장을 다 처리한 순간의 첫 번째 선형 층 가중치

model_C.eval()
correct_C = 0
total_C = 0
with torch.no_grad():
    for x_batch, y_batch in test_loader:
        preds = model_C(x_batch).argmax(dim=1)
        correct_C += (preds == y_batch).sum().item()
        total_C += y_batch.size(0)
acc_C = correct_C / total_C

# A에 대한 B, C의 첫 32장 직후 첫 번째 선형층 가중치 차이
diff_AB = (W_A - W_B).abs().max().item()
diff_AC = (W_A - W_C).abs().max().item()

print("[실험 A]")
print("첫 32장 후 A와의 최대 차이: 0 (자기 자신과의 비교)")
print(f"총 갱신 횟수: {steps_A}")
print(f"정답 수 / {total_A}: {correct_A} / {total_A}")
print(f"정확도: {acc_A * 100:.2f}%\n")

print("[실험 B]")
print(f"첫 32장 후 A와의 최대 차이: {diff_AB:.6e}")
print(f"총 갱신 횟수: {steps_B}")
print(f"정답 수 / {total_B}: {correct_B} / {total_B}")
print(f"정확도: {acc_B * 100:.2f}%\n")

print("[실험 C]")
print(f"첫 32장 후 A와의 최대 차이: {diff_AC:.6e}")
print(f"총 갱신 횟수: {steps_C}")
print(f"정답 수 / {total_C}: {correct_C} / {total_C}")
print(f"정확도: {acc_C * 100:.2f}%\n")
