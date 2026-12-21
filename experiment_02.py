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
loader_4 = DataLoader(train_dataset, batch_size=4, shuffle=False)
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

# D: 4장씩 8번 기울기 누적 후 1회 갱신
model_D = Net()
model_D.load_state_dict(init_state) # 같은 초기 가중치(init_state)로 초기화
optimizer_D = torch.optim.SGD(model_D.parameters(), lr=0.1, momentum=0.0)

steps_D = 0
samples_D = 0
W_D = None
accum_steps = 8

for epoch in range(epochs):
    model_D.train()
    optimizer_D.zero_grad()
    for batch_idx, (x_batch, y_batch) in enumerate(loader_4):
        outputs = model_D(x_batch)
        loss = criterion(outputs, y_batch) / accum_steps
        loss.backward()
        samples_D += x_batch.size(0)

        if (batch_idx + 1) % accum_steps == 0:
            optimizer_D.step()
            optimizer_D.zero_grad()
            steps_D += 1

            if W_D is None and samples_D == 32:
                W_D = model_D.net[0].weight.detach().clone() # D의 첫 32장을 다 처리한 순간의 첫 번째 선형 층 가중치

model_D.eval()
correct_D = 0
total_D = 0
with torch.no_grad():
    for x_batch, y_batch in test_loader:
        preds = model_D(x_batch).argmax(dim=1)
        correct_D += (preds == y_batch).sum().item()
        total_D += y_batch.size(0)
acc_D = correct_D / total_D

diff_AD = (W_A - W_D).abs().max().item()

print("[실험 A]")
print("첫 32장 후 A와의 최대 차이: 0 (자기 자신과의 비교)")
print(f"총 갱신 횟수: {steps_A}")
print(f"정답 수 / {total_A}: {correct_A} / {total_A}")
print(f"정확도: {acc_A * 100:.2f}%\n")

print("[실험 D]")
print(f"첫 32장 후 A와의 최대 차이: {diff_AD:.6e}")
print(f"총 갱신 횟수: {steps_D}")
print(f"정답 수 / {total_D}: {correct_D} / {total_D}")
print(f"정확도: {acc_D * 100:.2f}%\n")