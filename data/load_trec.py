import json
from textattack.datasets import Dataset

with open("datasets/trec/test.json", "r") as f:
    data = json.load(f)

dataset = Dataset(data)