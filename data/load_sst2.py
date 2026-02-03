import json
from textattack.datasets import Dataset

with open("datasets/sst2/test.json", "r") as f:
    data = json.load(f)

dataset = Dataset(data)