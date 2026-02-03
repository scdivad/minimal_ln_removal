"""
Usage:
    config.py list
    config.py show <config_name>
"""

from docopt import docopt
from pydantic import BaseModel, Field
from typing import Optional, Dict

class FinetuneConfig(BaseModel):
    # Architecture params
    model_name: str
    n_layers: int
    
    # Training params
    base_batch_size: int
    max_steps: int
    early_stop_step: int = 1_000_000 # i.e. don't stop early by default
    block_size: int = 1024
    target_batch_tokens: int = Field(default=2**19, description="Desired total tokens per batch")
    warmup_steps: int = 100
    weight_decay: float = 0.01
    learning_rate: float = 6e-4
    lr_scheduler_type: str = 'cosine_with_min_lr' #'constant_with_warmup'
    lr_scheduler_kwargs: dict = {"min_lr": 3e-4}
    save_steps: int = 100  # Save checkpoint every 100 steps, for larger models less often
    
    # Evaluation params
    num_eval_samples: int = 1000
    eval_steps: int = 100
    
    # Derived training params
    batch_size: int
    gradient_accumulation_steps: int
    
    # Auxiliary loss params
    aux_loss_weight: float = Field(default=0.0, description="Weight for the auxiliary loss to encourage uniform residual norms")
    gradient_checkpointing: bool = Field(default=False, description="Use gradient checkpointing to save memory")

    # Momentum for recomputing the moving average std which will be fixed at LN removal
    # low momentum: 
    momentum: float = Field(default=0.9, description="Recompute momentum")

    # Layernorm schedule params (GPT-2)
    gap_ln2: Optional[int]
    gap_ln1qk: Optional[int]
    gap_ln1v: Optional[int]
    gap_lnf: Optional[int]
    gap_eot: Optional[int]
    gap_bos: Optional[int]
    start_ln2: int
    start_ln1qk: int
    start_ln1v: int
    start_lnf: int
    start_eot: int
    start_bos: int
    
    # BERT-specific layernorm schedule params (optional, defaults to GPT-2 equivalents)
    gap_ln1: Optional[int] = None
    gap_cls: Optional[int] = None
    start_ln1: Optional[int] = None
    start_cls: Optional[int] = None

    # Option to remove only the last N layers (for partial LayerNorm removal)
    # If None, removes all layers (default behavior)
    ln2_remove_last_n: Optional[int] = None
    ln1_remove_last_n: Optional[int] = None




def make_bert_standard():
    # Fast schedule
    # Architecture params
    model_name = "bert-base-uncased"
    n_layers = 12
    
    # Training params
    base_batch_size = 32 # A100 with 80 GB VRAM, adapt for other chips
    max_steps = 1000  # Reduced from 2000 since we're only removing last 4 layers
    block_size = 512
    target_batch_tokens = 2**19
    warmup_steps = 20
    
    learning_rate: float = 1e-4
    lr_scheduler_type: str = 'cosine_with_min_lr' #'constant_with_warmup'
    lr_scheduler_kwargs: dict = {"min_lr": 2e-5}
    momentum = 0.9**(base_batch_size/32)
    weight_decay = 0.01

    # Calculate derived training params
    batch_size = base_batch_size
    desired_batch_size = target_batch_tokens / block_size
    gradient_accumulation_steps = int(desired_batch_size // batch_size)
    gradient_checkpointing = False 

    aux_loss_weight = 0.1

    # Evaluation params
    num_eval_samples = 1000
    eval_steps = 100
    save_steps = 100
    early_stop_step = 100000
    
    # Calculate layernorm schedule (BERT-specific)
    gap_ln2 = 10
    gap_ln1 = 10
    gap_cls = 10  
    
    start_ln2 = 20  # Start after warmup
    start_ln1 = start_ln2 + n_layers * gap_ln2
    start_cls = start_ln1 + n_layers * gap_ln1

    # GPT-2 specific fields (set to None or 0 for BERT)
    gap_ln1qk = None
    gap_ln1v = None
    gap_lnf = None
    gap_eot = None
    gap_bos = None
    start_ln1qk = 0
    start_ln1v = 0
    start_lnf = 0
    start_eot = 0
    start_bos = 0

    # Partial LayerNorm removal (set to None to remove all layers)
    # Example: ln2_remove_last_n=4 removes output LayerNorm only from layers 8-11
    ln2_remove_last_n = 4  # Remove last 4 output LayerNorms (layers 8-11)
    ln1_remove_last_n = 4  # Remove last 4 attention LayerNorms (layers 8-11)

    return FinetuneConfig(**locals())



FINETUNE_CONFIGS = {
    "bert-base": make_bert_standard(),
}



if __name__ == "__main__":
    main() 
