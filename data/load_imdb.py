# load_imdb.py
import json
from textattack.datasets import Dataset
with open("datasets/imdb/test.json", "r") as f:
    data = json.load(f)
dataset = Dataset(data)
