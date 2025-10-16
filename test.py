import torch
from avalanche.benchmarks.classic import SplitMNIST
from avalanche.models import SimpleMLP
from avalanche.training import Naive
from avalanche.training.plugins import EvaluationPlugin
from avalanche.evaluation.metrics import accuracy_metrics, loss_metrics
from avalanche.logging import InteractiveLogger
from torch.optim import SGD
from torch.nn import CrossEntropyLoss

# --------------------------
# 1️⃣ Recreate the benchmark
# --------------------------
benchmark = SplitMNIST(n_experiences=5, return_task_id=False, seed=42,shuffle=False)

# --------------------------
# 2️⃣ Recreate the same model architecture
# --------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
model = SimpleMLP(num_classes=benchmark.n_classes).to(device)
print(model)

# --------------------------
# 3️⃣ Load the saved weights
# --------------------------
model.load_state_dict(torch.load("final_splitmnist_model.pth"))
model.eval()
print("✅ Model loaded successfully.")

# --------------------------
# 4️⃣ Setup evaluation
# --------------------------
eval_plugin = EvaluationPlugin(
    accuracy_metrics(stream=True),
    loss_metrics(stream=True),
    loggers=[InteractiveLogger()]
)

cl_strategy = Naive(
    model,
    SGD(model.parameters(), lr=0.001, momentum=0.9),
    CrossEntropyLoss(),
    train_mb_size=500,
    train_epochs=1,
    eval_mb_size=100,
    device=device,
    evaluator=eval_plugin
)

# --------------------------
# 5️⃣ Evaluate on the whole test stream
# --------------------------
print("🔍 Evaluating saved model on full test stream...")
results = cl_strategy.eval(benchmark.test_stream)
print("\n✅ Evaluation complete.")
print("Results:", results)
