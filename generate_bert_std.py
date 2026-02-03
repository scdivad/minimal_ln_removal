"""
Generate standard deviations used for BERT layernorm removal.

Usage:
    generate_bert_std_dict.py [--model-name=<model>] [--output=<file>]

Options:
    --model-name=<model>  Name of BERT model to analyze [default: bert-base-uncased]
    --output=<file>       Output JSON file defaults to {model-name}_std_dicts.json
"""

import json
import torch

from docopt import docopt
from transformers import BertModel, BertTokenizer
import os
from transformers import BertForSequenceClassification

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def generate_bert_std_values(model_name, output_file):
    # Load BERT model and tokenizer
    tokenizer = BertTokenizer.from_pretrained(model_name)
    is_finetuned = os.path.isdir(model_name)

    # Option to use BertForSequenceClassification if loading fine-tuned model
    if is_finetuned:
        print(f"Loading fine-tuned model from: {model_name}")
        model = BertForSequenceClassification.from_pretrained(
            model_name,
            use_safetensors=False
        )
        # For BertForSequenceClassification, encoder is at model.bert.encoder
        encoder = model.bert.encoder
    else:
        print(f"Loading base model from HuggingFace: {model_name}")
        model = BertModel.from_pretrained(
            model_name,
            use_safetensors=True
        )
        # For BertModel, encoder is at model.encoder
        encoder = model.encoder
    
    model.to(device)
    model.eval()
    
    # Initialize dictionaries to store std values
 
    std_dict_accum = {}  # Accumulate sums
    std_cls_dict_accum = {}  # Accumulate sums
    sample_counts = {}
    def save_hook(name):
        def hook(module, input):
            hidden_states = input[0]  # Shape: [batch, seq_len, hidden_dim]
            
            # Calculate std for CLS token (position 0) and rest separately
            cls_std = hidden_states[:, 0, :].std().item()
            non_cls_std = hidden_states[:, 1:, :].std().item()
            
            # Accumulate values (not just store once)
            if name not in std_dict_accum:
                std_dict_accum[name] = 0.0
                std_cls_dict_accum[name] = 0.0
                sample_counts[name] = 0
            
            std_dict_accum[name] += non_cls_std
            std_cls_dict_accum[name] += cls_std
            sample_counts[name] += 1
        return hook
    
    # Register hooks on all LayerNorms
    handle_list = []
    n_layers = model.config.num_hidden_layers
    
    for i in range(n_layers):
        layer = encoder.layer[i] 
        
        # Hook on attention output LayerNorm (before it normalizes)
        layer_name_1 = f"bert.encoder.layer.{i}.attention.output.LayerNorm"
        h1 = layer.attention.output.LayerNorm.register_forward_pre_hook(save_hook(layer_name_1))
        
        # Hook on output LayerNorm (before it normalizes)
        layer_name_2 = f"bert.encoder.layer.{i}.output.LayerNorm"
        h2 = layer.output.LayerNorm.register_forward_pre_hook(save_hook(layer_name_2))
        
        handle_list.extend([h1, h2])
    
    sample_texts = [
        "the greatest musicians",
        "comes from the brave , uninhibited performances",
        "a muddle splashed with bloody beauty as vivid as any scorsese has ever given us .",
        "a beautifully",
        "to be as subtle and touching as the son 's room",
        "seems fresh",
        "is pretty damned funny .",
        "with his usual intelligence and subtlety",
        "khouri manages , with terrific flair , to keep the extremes of screwball farce and blood-curdling family intensity on one continuum .",
        "so much like a young robert deniro",
        "fashioning an engrossing entertainment out",
        "gorgeous and deceptively minimalist",
        "spiffy animated feature",
        "often lingers just as long on the irrelevant as on the engaging , which gradually turns what time is it there ?",
        "the stories are woven together skilfully , the magnificent swooping aerial shots are breathtaking , and the overall experience is awesome .",
        "proves once again he has n't lost his touch , bringing off a superb performance in an admittedly middling film ."
    ]    
    for sample_text in sample_texts:
        # Tokenize with automatic attention_mask
        inputs = tokenizer(
            sample_text,
            padding=True,
            truncation=True,
            max_length=512,  # BERT max length
            return_tensors="pt"
        ).to(device)
        
        # inputs["attention_mask"] is automatically created!
        with torch.no_grad():
            model(**inputs)
    # Remove all hooks
    for handle in handle_list:
        handle.remove()
    std_dict = {k: v / sample_counts[k] for k, v in std_dict_accum.items()}
    std_cls_dict = {k: v / sample_counts[k] for k, v in std_cls_dict_accum.items()}
    # Create output dictionary
    combined_dict = {
        "std_dict": std_dict,
        "std_cls_dict": std_cls_dict
    }
    
    # Save to file
    with open(output_file, "w") as f:
        json.dump(combined_dict, f, indent=4)
    
    print(f"\nSaved std values to {output_file}")
    print(f"Found {len(std_dict)} layers")
    print(f"Keys: {list(std_dict.keys())[:3]}...")  # Show first few keys

if __name__ == "__main__":
    args = docopt(__doc__)
    model_name = args.get("--model-name", "bert-base-uncased")
    output_file = args.get("--output")
    if output_file is None:
        output_file = f"{model_name}_std_dicts.json"
    
    print(f"Model name: {model_name}")
    print(f"Output file: {output_file}")
    generate_bert_std_values(model_name, output_file)