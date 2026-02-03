# load_ag_news.py
import json
from textattack.datasets import Dataset
with open("datasets/ag_news/test.json", "r") as f:
    data = json.load(f)
dataset = Dataset(data)
