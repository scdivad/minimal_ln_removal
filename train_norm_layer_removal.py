import os
from sklearn.metrics import accuracy_score
from pprint import pprint
import numpy as np
import argparse
from pprint import pprint
import datasets
import gc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tqdm
import transformers
import wandb
from datetime import datetime
from ln_removal.config import FINETUNE_CONFIGS
from ln_removal.prepare_dataset_bert import prepare_dataset  
from torch import Tensor
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
from ln_removal.std_dicts import std_dicts
from pydantic import BaseModel, Field
from typing import Dict, Optional, Callable, Any
device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(1337)
_USE_WANDB = False
class CustomTrainer(Trainer):
    def __init__(self, *args, aux_loss_weight=0.1, **kwargs):
        super().__init__(*args, **kwargs)
        self.aux_loss_weight = aux_loss_weight
        self.pre_ln_f_activations = None
        if self.aux_loss_weight > 0 and hasattr(self.model, 'bert'):
            # Register forward hook to capture activations before ln_f
            def pre_ln_f_hook(module, input):
                # Store the input to ln_f (which is what we want to normalize)
                self.pre_ln_f_activations = input[0]
                return input
            final_norm = self.model.bert.encoder.layer[-1].output.LayerNorm
            final_norm.register_forward_pre_hook(pre_ln_f_hook)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Compute CE loss with an auxiliary loss to encourage uniform residual norms."""
        # Regular forward pass - hook will capture activations before ln_f
        outputs = model(**inputs)
        loss = outputs.loss
        
        # Skip auxiliary loss calculation if weight is 0 or no activations captured
        if self.aux_loss_weight == 0 or self.pre_ln_f_activations is None:
            return (loss, outputs) if return_outputs else loss
        
        # Get input_ids for identifying special tokens
        input_ids = inputs["input_ids"]
        
        # Identify BOS and EOS tokens
        # BOS is the first token (position 0)
        cls_token_id = 101 
        sep_token_id = 102
        pad_token_id = 0

        cls_positions = (input_ids == cls_token_id)
        sep_positions = (input_ids == sep_token_id)
        pad_positions = (input_ids == pad_token_id)
        
        
        # Create a mask for non-BOS/EOS positions
        non_special_positions = ~(cls_positions | sep_positions | pad_positions)
        
        # Calculate norm statistics from the captured activations
        # We need to reshape the activations to match the input_ids shape for masking
        hidden_states = self.pre_ln_f_activations
        
        # Compute std along feature dimension for each position
        with torch.no_grad():  # Only for computing statistics, not affecting gradients
            mean = hidden_states.mean(dim=-1, keepdim=True)
            # Compute variance 
            var = ((hidden_states - mean) ** 2).mean(dim=-1)
            # Compute standard deviation
            std = torch.sqrt(var + 1e-5)  # Adding epsilon for numerical stability
            
            # Get target std from non-special positions
            # Create flattened masks aligned with the std tensor
            batch_size, seq_len = input_ids.size()
            flat_std = std.view(-1)
            flat_non_special = non_special_positions.view(-1)
            
            # Extract valid standard deviations using the mask
            valid_stds = flat_std[flat_non_special]
            
            if valid_stds.numel() > 0:
                target_std = valid_stds.mean()
            else:
                # Fallback if no valid positions
                target_std = torch.tensor(1.0, device=std.device)
        
        # Now compute the loss with gradients
        # Recompute mean and std with gradient tracking enabled
        mean_with_grad = hidden_states.mean(dim=-1, keepdim=True)
        centered = hidden_states - mean_with_grad
        var_with_grad = (centered ** 2).mean(dim=-1)
        std_with_grad = torch.sqrt(var_with_grad + 1e-5)
        aux_loss = self.aux_loss_weight * ((std_with_grad - target_std) ** 2).mean()
        if _USE_WANDB:
            try:
                is_main_process = torch.distributed.get_rank() == 0 if torch.distributed.is_initialized() else True
            except:
                is_main_process = True
                
            if is_main_process:
                # Compute statistics for logging using the already computed values
                with torch.no_grad():
                    flat_cls = cls_positions.view(-1)
                    flat_sep = sep_positions.view(-1)
                    flat_std_for_log = std_with_grad.view(-1)  # Use std_with_grad since std was deleted
                    
                    cls_std_val = flat_std_for_log[flat_cls].mean().item() if flat_cls.any() else 0
                    sep_std_val = flat_std_for_log[flat_sep].mean().item() if flat_sep.any() else 0
                    
                    wandb.log({
                        "target_std": target_std.item(),
                        "avg_std": std_with_grad.mean().item(),  # Use std_with_grad
                        "cls_std": cls_std_val,  # Changed from bos_std
                        "sep_std": sep_std_val,  # Changed from eos_std
                        "aux_loss": aux_loss.item(),
                        "main_loss": loss.item()  # This is before aux_loss is added
                    })
        # Free up memory - important to avoid OOM errors
        self.pre_ln_f_activations = None
        del std, var
        loss = loss + aux_loss
        
        return (loss, outputs) if return_outputs else loss

class FakeLayerNorm(nn.Module):
    def __init__(self, n_embd, n_ctx, layer, bias, init_average_std, init_cls_std, grad_acc_steps=1, momentum=0.1, cls_special_treatment=False):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n_embd))
        self.bias = nn.Parameter(torch.zeros(n_embd)) if bias else None
        self.layer = layer
        self.n_embd = n_embd
        self.n_ctx = n_ctx
        # Core flags
        self.register_buffer("is_fake", torch.tensor(False))
        self.register_buffer("cls_special_treatment", torch.tensor(cls_special_treatment))
        self.register_buffer("momentum", torch.tensor(float(momentum)))
        self.register_buffer("grad_acc_steps", torch.tensor(grad_acc_steps))
        
        # Decide direction of math
        if os.environ.get("EXP_CORRECT_CLS", "0") == "1":
            std_dim = n_ctx
        else:
            std_dim = n_embd


        self.register_buffer("real_average_std", torch.tensor(float(init_average_std)))
        self.register_buffer("real_cls_std", torch.tensor(float(init_cls_std)))

        self.register_buffer("average_std_buffer", torch.ones(std_dim, device=device) * init_average_std)
        if self.cls_special_treatment.item():
            # Special handling for position 0
            self.average_std_buffer[0] = init_cls_std
            self.register_buffer("cls_std_buffer", torch.ones(std_dim, device=device) * init_cls_std)        
        else:
            self.register_buffer("cls_std_buffer", torch.ones(std_dim, device=device) * init_average_std)
    
    
    @property
    def is_fake_prop(self):
        return bool(self.is_fake.item())
    
    @is_fake_prop.setter 
    def is_fake_prop(self, value):
        self.is_fake.fill_(bool(value))
    
   
    

    @property
    def cls_special_treatment_prop(self):
        return bool(self.cls_special_treatment.item())
    
    @cls_special_treatment_prop.setter
    def cls_special_treatment_prop(self, value):
        self.cls_special_treatment.fill_(bool(value))
    
    @property
    def real_average_std_prop(self):
        return float(self.real_average_std.item())
    
    @real_average_std_prop.setter
    def real_average_std_prop(self, value):
        self.real_average_std.fill_(float(value))
    
    @property
    def real_cls_std_prop(self):
        return float(self.real_cls_std.item())
    
    @real_cls_std_prop.setter
    def real_cls_std_prop(self, value):
        self.real_cls_std.fill_(float(value))
    


    @torch.no_grad()
    def recompute_average_std(self, x: torch.Tensor):
        if self.cls_special_treatment.item():
            # Taking std over model dim
            std = (x.var(dim=-1, unbiased=False) + 1e-5).sqrt()
            # averaging over the batch dimentaion
            std = std.mean(dim=0) 
            # averaging over sequence postions
            if os.environ.get("EXP_NON_CLS_AVERAGE_STD", "0") == "1":
                average_std = std[1:].mean().detach().item()
            else:
                average_std = std.mean().detach().item()
            cls_std = std[0].detach().item()
            self.real_average_std_prop = self.momentum * self.real_average_std_prop + (1-self.momentum) * average_std
            self.real_cls_std_prop = self.momentum * self.real_cls_std_prop + (1-self.momentum) * cls_std
        else:
            # Taking std over model dim
            std = (x.var(dim=-1, unbiased=False) + 1e-5).sqrt()
            # Averaging over everything else
            mean_std = std.mean().detach().item()
            self.real_average_std_prop = self.momentum * self.real_average_std_prop +  (1-self.momentum) * mean_std
            self.real_cls_std_prop = self.momentum * self.real_cls_std_prop +  (1-self.momentum) * mean_std

    def sync_std(self):
        """Sync the average and cls std values (that are used in the forward pass) with the real std values."""
        with torch.no_grad():
            # Create new tensors instead of modifying in-place because we don't want to track gradients for these
            # This is conditional on the recomputation mode
            if self.cls_special_treatment.item():
                new_average_std = self.average_std_buffer.clone()
                new_average_std[1:] = torch.ones_like(new_average_std[1:]) * self.real_average_std.item()
                new_average_std[0] = self.real_cls_std.item()
                self.average_std_buffer = new_average_std.detach().requires_grad_(False)
            else:
                self.average_std_buffer = torch.ones_like(self.average_std_buffer) * self.real_average_std.item()
            
            if self.cls_special_treatment.item():
                new_cls_std = torch.ones_like(self.cls_std_buffer) * self.real_cls_std.item()
            else:
                new_cls_std = torch.ones_like(self.cls_std_buffer) * self.real_average_std.item()
            self.cls_std_buffer = new_cls_std.detach().requires_grad_(False)

    # use with torch.no_grad()
    def sync_std_in_place(self):
        with torch.no_grad():
            if self.cls_special_treatment.item():
                temp = self.average_std_buffer.clone()
                temp[1:] = self.real_average_std.item()
                temp[0] = self.real_cls_std.item()
                self.average_std_buffer.copy_(temp)  # ✅ In-place update!
            else:
                self.average_std_buffer.fill_(self.real_average_std.item())
            
            if self.cls_special_treatment.item():
                self.cls_std_buffer.fill_(self.real_cls_std.item())
            else:
                self.cls_std_buffer.fill_(self.real_average_std.item())


    def disable_cls_special_treatment(self):
       self.cls_special_treatment.fill_(False)
       if self.cls_special_treatment.item():
        with torch.no_grad():
        # Special treatment of position 0 is now disabled
            if len(self.average_std_buffer) > 1:
                self.average_std_buffer[0] = self.average_std_buffer[1]
            else:
                # If buffer has only 1 element, just keep it as is
                pass
            if len(self.cls_std_buffer) > 1:
                self.cls_std_buffer[0] = self.cls_std_buffer[1]
            else:
                # If buffer has only 1 element, just keep it as is
                pass

    def forward(self, input, std_type="avg"):
        is_fake_value = self.is_fake.item()
        self.recompute_average_std(input)
        if is_fake_value:
            if os.environ.get("EXP_RECOMPUTE_STD_ON_FAKE", "0") == "1":
                with torch.no_grad():
                    self.sync_std()

            assert std_type in ["avg", "cls"]
            std = self.average_std_buffer if std_type == "avg" else self.cls_std_buffer
            if os.environ.get("EXP_CORRECT_CLS", "0") == "1":
                return (
                    (input - input.mean(-1, keepdim=True)) / std.view(1, -1, 1) * self.weight
                    + self.bias
                    if self.bias is not None
                    else input * self.weight
                )
            else: 
                return (
                    (input - input.mean(-1, keepdim=True)) / std * self.weight
                    + self.bias
                    if self.bias is not None
                    else input * self.weight
                )
        else:
            if os.environ.get("EXP_RECOMPUTE_STD_ON_REAL", "0") == "1":
                with torch.no_grad():
                    self.sync_std()
            return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)
    

def replace_layernorm_with_fake_layernorm(model, std_dict, std_cls_dict, grad_acc_steps=1, momentum=0.1):
    n_layers = model.config.num_hidden_layers  # BERT uses num_hidden_layers
    n_ctx = model.config.max_position_embeddings  # BERT uses max_position_embeddings
    n_embd = model.config.hidden_size  # Or: model.bert.encoder.layer[0].output.LayerNorm.weight.shape[0]
    
    for i in range(n_layers):
        block = model.bert.encoder.layer[i]

        # Store original weights
        ln_1_weight = block.attention.output.LayerNorm.weight.clone().detach()
        ln_1_bias = block.attention.output.LayerNorm.bias.clone().detach() if block.attention.output.LayerNorm.bias is not None else None
        ln_2_weight = block.output.LayerNorm.weight.clone().detach()
        ln_2_bias = block.output.LayerNorm.bias.clone().detach() if block.output.LayerNorm.bias is not None else None
        
        # Replace attention.output.LayerNorm
        layer_1 = f"bert.encoder.layer.{i}.attention.output.LayerNorm"  # Different name
        block.attention.output.LayerNorm = FakeLayerNorm(
            n_embd=n_embd,
            n_ctx=n_ctx,
            layer=layer_1,
            bias=block.attention.output.LayerNorm.bias is not None,
            init_average_std=std_dict.get(layer_1, 1.0),  # Use .get() with default
            init_cls_std=std_cls_dict.get(layer_1, 1.0),
            grad_acc_steps=grad_acc_steps,
            momentum=momentum)
        
        # Replace output.LayerNorm
        layer_2 = f"bert.encoder.layer.{i}.output.LayerNorm"  # Different name
        block.output.LayerNorm = FakeLayerNorm(
            n_embd=n_embd,
            n_ctx=n_ctx,
            layer=layer_2,
            bias=block.output.LayerNorm.bias is not None,
            init_average_std=std_dict.get(layer_2, 1.0),
            init_cls_std=std_cls_dict.get(layer_2, 1.0),
            grad_acc_steps=grad_acc_steps,
            momentum=momentum)
        

        block.attention.output.LayerNorm.weight = nn.Parameter(ln_1_weight)
        if ln_1_bias is not None:
            block.attention.output.LayerNorm.bias = nn.Parameter(ln_1_bias)
        block.output.LayerNorm.weight = nn.Parameter(ln_2_weight)
        if ln_2_bias is not None:
            block.output.LayerNorm.bias = nn.Parameter(ln_2_bias)

def finetune(model, training_args, tokenized, data_collator, config, pile_eval_dataset=None, remove_ln=False, checkpoint_step=None):
    def disable_ln_mlp(block_index):
        model.bert.encoder.layer[block_index].output.LayerNorm.is_fake_prop = True
        print(f"disabled ln_2 for block {block_index}")

    def disable_ln_attention(block_index):
        model.bert.encoder.layer[block_index].attention.output.LayerNorm.is_fake_prop = True
        print(f"disabled ln_1 for block {block_index}")

    def disable_cls_std(block_index):
        model.bert.encoder.layer[block_index].attention.output.LayerNorm.disable_cls_special_treatment()
        model.bert.encoder.layer[block_index].output.LayerNorm.disable_cls_special_treatment()
        print(f"disabled cls std for block {block_index}")

    def compute_metrics(eval_pred):
        print("DEBUG: compute_metrics called!")
        predictions, labels = eval_pred
        print(f"DEBUG - predictions shape: {predictions.shape}, labels shape: {labels.shape}")
        print(f"DEBUG - predictions dtype: {predictions.dtype}, labels dtype: {labels.dtype}")
    
        predictions = np.argmax(predictions, axis=1)
        accuracy = accuracy_score(labels, predictions)
        print(f"DEBUG - computed accuracy: {accuracy:.4f}")
        
        return {"accuracy": accuracy}

    class LNRemover:
        """
        Schedules the "removal" of LayerNorms by calling the disable function.

        Args:
            remove_last_n: If specified, only remove LayerNorm from the last N layers.
                          For example, remove_last_n=4 on a 12-layer model removes layers 8-11.
                          If None, removes all layers (default behavior).
        """

        def __init__(self, start_step, layer_gap_steps, function, trainer=None,
                     min_validation_accuracy=0.97, check_interval=100, remove_last_n=None):
            self.n_layers = len(model.bert.encoder.layer)  # Get layers dynamically
            self.start_step = start_step
            self.layer_gap_steps = layer_gap_steps
            self.function = function
            self.trainer = trainer  # Store trainer reference
            self.min_validation_accuracy = min_validation_accuracy  # Minimum accuracy threshold
            self.check_interval = check_interval  # Steps between validation checks

            # Support for removing only last N layers
            self.remove_last_n = remove_last_n
            if remove_last_n is not None:
                self.first_layer_to_remove = self.n_layers - remove_last_n
                self.layers_to_remove = remove_last_n
                print(f"LNRemover configured to remove last {remove_last_n} layers (layers {self.first_layer_to_remove}-{self.n_layers-1})")
            else:
                self.first_layer_to_remove = 0
                self.layers_to_remove = self.n_layers

            # Initialize current_layer_index to one before the first layer to remove
            self.current_layer_index = self.first_layer_to_remove - 1
            self.last_validation_accuracy = 0.0  # Track last validation accuracy
            self.last_validation_check_step = None  # Track last check step
            self.last_layer_removed_at_step = None  # Track last layer removed at step
            self.all_done = False  # Flag to stop checking once all layers are processed


        def detect_current_state(self, model, layer_type='ln2'):
            """
            Detect which layers have already been removed by checking is_fake_prop.
            layer_type: 'ln2' for output.LayerNorm, 'ln1' for attention.output.LayerNorm

            Only scans layers within the removal range (respects remove_last_n setting).
            """
            last_removed_index = self.first_layer_to_remove - 1  # Start one before first layer to remove

            # Only scan layers within our removal range
            for i in range(self.first_layer_to_remove, self.n_layers):
                layer = model.bert.encoder.layer[i]
                if layer_type == 'ln2':
                    ln_module = layer.output.LayerNorm
                elif layer_type == 'ln1':
                    ln_module = layer.attention.output.LayerNorm
                else:
                    continue

                if isinstance(ln_module, FakeLayerNorm) and ln_module.is_fake_prop:
                    last_removed_index = i
                else:
                    # Found a layer that hasn't been removed yet, stop here
                    break

            if last_removed_index >= self.first_layer_to_remove:
                self.current_layer_index = last_removed_index
                self.last_layer_removed_at_step = 0  # Set to a value so it's not None
                self.last_validation_check_step = 0  # Will trigger check at next step
                print(f"Detected {layer_type} already removed up to layer {last_removed_index}")
                print(f"  (Removal range: layers {self.first_layer_to_remove}-{self.n_layers-1})")
                print(f"  Initialized state: will check validation at next step >= {self.check_interval}")
            else:
                self.current_layer_index = self.first_layer_to_remove - 1
                print(f"No {layer_type} layers detected as removed yet in range {self.first_layer_to_remove}-{self.n_layers-1}")

            return self.current_layer_index
        def __call__(self, step):
            # Skip if all layers have been processed
            if self.all_done:
                return

            # Check if we're using validation-based layer norm removal
            if self.trainer is not None and self.layer_gap_steps is not None and self.layer_gap_steps > 0:
                if step >= self.start_step:
                    next_layer_to_check = self.current_layer_index + 1

                    # Case 1: No layers removed yet in our range - remove first layer at start_step
                    if self.current_layer_index < self.first_layer_to_remove and next_layer_to_check < self.n_layers:
                        # Remove the first layer in our range immediately at start_step
                        print(f"\n{'='*60}")
                        print(f"Step {step}: Removing layer norm for layer {next_layer_to_check} (first layer in range {self.first_layer_to_remove}-{self.n_layers-1})")
                        print(f"{'='*60}")

                        self.function(next_layer_to_check)
                        self.current_layer_index = next_layer_to_check
                        self.last_layer_removed_at_step = step
                        self.last_validation_check_step = step
                        self.log_event(step, next_layer_to_check)
                        return

                    # Case 2: A layer has been removed, check validation periodically
                    elif self.current_layer_index >= self.first_layer_to_remove and self.last_layer_removed_at_step is not None:
                        if self.last_validation_check_step is None:
                            steps_since_last_check = self.check_interval  # Force immediate check
                        else:
                            steps_since_last_check = step - self.last_validation_check_step

                        
                        if steps_since_last_check >= self.check_interval:
                            # Time to check validation
                            print(f"\n{'='*60}")
                            print(f"Step {step}: Checking validation accuracy for layer {self.current_layer_index}...")
                            print(f"  (Last check was {steps_since_last_check} steps ago)")
                            print(f"{'='*60}")
                            
                            self.trainer.model.eval()
                            eval_results = self.trainer.evaluate(eval_dataset=self.trainer.eval_dataset)
                            
                            validation_accuracy = (
                                eval_results.get('eval_accuracy') or 
                                eval_results.get('accuracy') or 
                                0.0
                            )
                            self.last_validation_accuracy = validation_accuracy
                            self.last_validation_check_step = step
                            
                            print(f"Current validation accuracy: {validation_accuracy:.4f} ({validation_accuracy*100:.2f}%)")
                            print(f"Required accuracy: {self.min_validation_accuracy:.4f} ({self.min_validation_accuracy*100:.2f}%)")
                            
                            if validation_accuracy >= self.min_validation_accuracy:
                                print(f"✓ Validation accuracy {validation_accuracy:.4f} >= {self.min_validation_accuracy:.4f}")
                                print(f"  Layer {self.current_layer_index} passed validation!")
                                
                                # Proceed to next layer if available (no schedule constraint)
                                if next_layer_to_check < self.n_layers:
                                    print(f"\n  Proceeding to remove layer norm for layer {next_layer_to_check}")
                                    self.function(next_layer_to_check)
                                    self.current_layer_index = next_layer_to_check
                                    self.last_layer_removed_at_step = step
                                    self.last_validation_check_step = step
                                    self.log_event(step, next_layer_to_check)
                                    return
                                else:
                                    print(f"  All layers in range {self.first_layer_to_remove}-{self.n_layers-1} have been processed.")
                                    self.all_done = True
                                    return
                            else:
                                print(f"✗ Validation accuracy {validation_accuracy:.4f} < {self.min_validation_accuracy:.4f}")
                                print(f"  Will check again in {self.check_interval} steps (at step {step + self.check_interval})")
                                return
            

            # FALLBACK: Original logic for cases without validation (trainer is None or special cases)
            else:
                if self.layer_gap_steps is None:
                    if step == self.start_step:
                        self.function()
                        self.log_event(step)
                elif self.layer_gap_steps == 0:
                    if step == self.start_step:
                        # Remove all layers in our range at once
                        [self.function(i) for i in range(self.first_layer_to_remove, self.n_layers)]
                        self.log_event(step)
                elif (step - self.start_step) % self.layer_gap_steps == 0:
                    # Calculate which layer in our range to remove
                    layer_offset = (step - self.start_step) // self.layer_gap_steps
                    layer_index = self.first_layer_to_remove + layer_offset
                    if self.first_layer_to_remove <= layer_index < self.n_layers:
                        self.function(layer_index)
                        self.log_event(step, layer_index)
        def log_event(self, step, layer_index=None):
            if _USE_WANDB:
                event_name = f"{self.function.__name__}"
                if layer_index is not None:
                    event_name += f"_layer_{layer_index}"
                # Log a nan value - it will show up at the top of the graph in wandb
                wandb.log({event_name: float('nan')}, step=step)

                if layer_index is not None:
                    wandb.log({
                        f"validation_accuracy_at_layer_{layer_index}_removal": self.last_validation_accuracy
                    }, step=step)

        def log(self):
            if _USE_WANDB:
                wandb.log(
                    {
                        f"{self.function.__name__}.start_step": self.start_step,
                        f"{self.function.__name__}.layer_gap_steps": self.layer_gap_steps,
                        f"{self.function.__name__}.min_validation_accuracy": self.min_validation_accuracy,
                    }
        
                )


    class LNRemoverCallback(TrainerCallback):
        def __init__(self, ln_removers):
            self.ln_removers = ln_removers

        def on_step_begin(self, args, state, control, **kwargs):
            print(f"on_step_begin: {state.global_step}")
            # Iterate over the ln_removers
            for ln_remover in self.ln_removers:
                ln_remover(state.global_step)
                ln_remover.log()
            return control


    class LogFakeLayerNormState(TrainerCallback):
        def __init__(self, model):
            self.model = model
    
        def on_step_begin(self, args, state, control, **kwargs):
            """Log to wandb: block number, mode, cls_special_treatment, average_std_buffer, cls_std_buffer, etc."""
            if not _USE_WANDB:
                return control
            
            # Check if first layer has FakeLayerNorm
            if isinstance(self.model.bert.encoder.layer[0].attention.output.LayerNorm, FakeLayerNorm):
                for i, layer in enumerate(self.model.bert.encoder.layer):
                    # Log attention output LayerNorm (ln_1 equivalent)
                    attn_ln = layer.attention.output.LayerNorm
                    wandb.log({
                        f"block_{i}_attn_ln_real_average_std": attn_ln.real_average_std_prop,
                        f"block_{i}_attn_ln_real_cls_std": attn_ln.real_cls_std_prop,
                        f"block_{i}_attn_ln_average_std_0": attn_ln.average_std_buffer[0].item(),
                        f"block_{i}_attn_ln_average_std_1": attn_ln.average_std_buffer[1].item() if len(attn_ln.average_std_buffer) > 1 else attn_ln.average_std_buffer[0].item(),
                        f"block_{i}_attn_ln_cls_std_0": attn_ln.cls_std_buffer[0].item(),
                        f"block_{i}_attn_ln_cls_std_1": attn_ln.cls_std_buffer[1].item() if len(attn_ln.cls_std_buffer) > 1 else attn_ln.cls_std_buffer[0].item(),
                    }, step=state.global_step)
                    
                    # Log output LayerNorm (ln_2 equivalent)
                    output_ln = layer.output.LayerNorm
                    wandb.log({
                        f"block_{i}_output_ln_real_average_std": output_ln.real_average_std_prop,
                        f"block_{i}_output_ln_real_cls_std": output_ln.real_cls_std_prop,
                        f"block_{i}_output_ln_average_std_0": output_ln.average_std_buffer[0].item(),
                        f"block_{i}_output_ln_average_std_1": output_ln.average_std_buffer[1].item() if len(output_ln.average_std_buffer) > 1 else output_ln.average_std_buffer[0].item(),
                        f"block_{i}_output_ln_cls_std_0": output_ln.cls_std_buffer[0].item(),
                        f"block_{i}_output_ln_cls_std_1": output_ln.cls_std_buffer[1].item() if len(output_ln.cls_std_buffer) > 1 else output_ln.cls_std_buffer[0].item(),
                    }, step=state.global_step)
            
            return control
    class SaveAtSpecificStepsCallback(TrainerCallback):
        """Callback to save checkpoints at specific steps specified by the user."""
        
        def __init__(self, save_steps=None):
            """
            Initialize the callback with the steps to checkpoint at.
            
            Args:
                save_steps: List of specific steps at which to save checkpoints
            """
            self.save_steps = save_steps or []
            
        def on_step_end(self, args, state, control, **kwargs):
            """Check if current step is in the list of steps to save checkpoints at."""
            if state.global_step in self.save_steps:
                # Use Trainer's existing checkpoint logic
                control.should_save = True
                
                # Force saving even if we just saved recently
                control.should_save_model = True
                
                print(f"Triggering checkpoint at step {state.global_step}")
                
                # Log to wandb if enabled
                if _USE_WANDB:
                    wandb.log({"custom_checkpoint": state.global_step}, step=state.global_step)
                    
            return control

    class CheckFakeLayerNormStateAfterLoading(TrainerCallback):
        def __init__(self, model, ln_removers=None):
            self.model = model
            self.ln_removers = ln_removers
        
        def on_train_begin(self, args, state, control, **kwargs):
            """Print FakeLayerNorm states after checkpoint is loaded, just before training begins"""
            print("\n===== FakeLayerNorm States After Checkpoint Loading =====")
            print(f"Environment settings:")
            print(f"  EXP_CORRECT_CLS: {os.environ.get('EXP_CORRECT_CLS', '0')}")
            print(f"  EXP_RECOMPUTE_STD_ON_FAKE: {os.environ.get('EXP_RECOMPUTE_STD_ON_FAKE', '0')}")
            print(f"  EXP_RECOMPUTE_STD_ON_REAL: {os.environ.get('EXP_RECOMPUTE_STD_ON_REAL', '0')}")
            print(f"  EXP_NON_CLS_AVERAGE_STD: {os.environ.get('EXP_NON_CLS_AVERAGE_STD', '0')}")
            
            print("\nChecking if layers are fake after loading checkpoint:")
            if isinstance(self.model.bert.encoder.layer[0].attention.output.LayerNorm, FakeLayerNorm):
                for i, layer in enumerate(self.model.bert.encoder.layer):
                    print(f"Block {i}:")
                    attn_ln = layer.attention.output.LayerNorm
                    output_ln = layer.output.LayerNorm
                    print(f"  attn_ln.is_fake_prop: {attn_ln.is_fake_prop}")
                    print(f"  attn_ln.cls_special_treatment_prop: {attn_ln.cls_special_treatment_prop}")
                    print(f"  output_ln.is_fake_prop: {output_ln.is_fake_prop}")
                    print(f"  output_ln.cls_special_treatment_prop: {output_ln.cls_special_treatment_prop}")
            else:
                print("Not removing layernorm!")
            print("========================================\n")
            
            if self.ln_removers and isinstance(self.model.bert.encoder.layer[0].attention.output.LayerNorm, FakeLayerNorm):
                for ln_remover in self.ln_removers:
                    # Determine which layer type this remover handles
                    if ln_remover.function == disable_ln_mlp:
                        ln_remover.detect_current_state(self.model, layer_type='ln2')
                    elif ln_remover.function == disable_ln_attention:
                        ln_remover.detect_current_state(self.model, layer_type='ln1')
            return control




    model_name = config.model_name
    training_config = config
    class StopAfterNStepsCallback(TrainerCallback):
        def __init__(self, early_stop_step):
            self.early_stop_step = early_stop_step
            
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step >= self.early_stop_step:
                control.should_training_stop = True
                return control
    


    
    ln_removers = [
    LNRemover(
        training_config.start_ln2,
        training_config.gap_ln2,
        disable_ln_mlp,
        trainer=None,  # Will be set later
        min_validation_accuracy=0.97,
        check_interval=100,
        remove_last_n=getattr(training_config, 'ln2_remove_last_n', None)
    ),
    LNRemover(
        training_config.start_ln1,
        training_config.gap_ln1,
        disable_ln_attention,
        trainer=None,  # Will be set later
        min_validation_accuracy=0.97,
        check_interval=100,
        remove_last_n=getattr(training_config, 'ln1_remove_last_n', None)
    ),
    ]
    if os.environ.get("EXP_CORRECT_CLS", "0") == "1":
        ln_removers.append(LNRemover(
            training_config.start_cls, 
            training_config.gap_cls, 
            disable_cls_std,
            trainer=None,  # Will be set later
            min_validation_accuracy=0.97,
            check_interval=20
        ))
    callbacks = [
        StopAfterNStepsCallback(config.early_stop_step),
    ]

    if remove_ln:
        callbacks.append(LNRemoverCallback(ln_removers))
        callbacks.append(LogFakeLayerNormState(model))
        callbacks.append(CheckFakeLayerNormStateAfterLoading(model, ln_removers=ln_removers))  
        
    if checkpoint_step:
        callbacks.append(SaveAtSpecificStepsCallback(save_steps=[checkpoint_step]))
        print(f"Will save checkpoint at step: {checkpoint_step}")
    

    
    eval_datasets = tokenized["validation"]

    print(f"Using validation set for evaluation (size: {len(eval_datasets)})")
    print(f"Test set will be used only for final evaluation (size: {len(tokenized['test'])})")

    aux_loss_weight = config.aux_loss_weight
    if aux_loss_weight != 0:
        trainer = CustomTrainer(
            model=model,
            args=training_args,
            train_dataset=tokenized["train"],
            eval_dataset=eval_datasets,
            data_collator=data_collator,
            callbacks=callbacks,
            aux_loss_weight=aux_loss_weight,
            compute_metrics=compute_metrics,
        )
    else:
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized["train"],
            eval_dataset=eval_datasets,
            data_collator=data_collator,
            callbacks=callbacks,
            compute_metrics=compute_metrics,
        )
    if remove_ln:
        for callback in callbacks:
            if isinstance(callback, LNRemoverCallback):
                for ln_remover in callback.ln_removers:
                    ln_remover.trainer = trainer 


    if training_args.resume_from_checkpoint:
        import torch.serialization
        original_load = torch.load
        
        def patched_load(*args, **kwargs):
            # If weights_only is not explicitly set, default to False for checkpoint loading
            if 'weights_only' not in kwargs:
                kwargs['weights_only'] = False
            return original_load(*args, **kwargs)
    
        torch.load = patched_load
        print("Patched torch.load for checkpoint compatibility (weights_only=False)")

    # new initial testing code
    trainer = CustomTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],  # or your test dataset
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=callbacks,
        aux_loss_weight=getattr(config, 'aux_loss_weight', 0.1)
    )

    # Evaluate before training to get initial accuracy
    print("\n" + "="*60)
    print("Evaluating initial model performance (before fine-tuning)...")
    print("="*60)
    initial_metrics = trainer.evaluate()
    print(f"length of test is {len(tokenized['test'])}") 
    print(f"Initial test accuracy: {initial_metrics.get('eval_accuracy', initial_metrics.get('accuracy', 'N/A')):.4f}")
    print("="*60 + "\n")
    # end testing code
    trainer.train(
        resume_from_checkpoint=training_args.resume_from_checkpoint
    )

    if training_args.resume_from_checkpoint:
        torch.load = original_load
        print("Restored original torch.load")
        
    print("\n" + "="*60)
    print("FINAL EVALUATION ON TEST SET")
    print("="*60)
    tokenized, _ = prepare_dataset(model_name)
    print(f"length of test is {len(tokenized['test'])}")
    test_results = trainer.evaluate(eval_dataset=tokenized["test"])
    print(f"Final test accuracy: {test_results.get('eval_accuracy', 0.0):.4f} ({test_results.get('eval_accuracy', 0.0)*100:.2f}%)")
    print(f"Final test loss: {test_results.get('eval_loss', 0.0):.4f}")
    acc = test_results.get("eval_accuracy", 0.0)
    final_model_path = f"final_model_{acc}"
    print(f"\nSaving final model to {final_model_path}...")
    trainer.save_model(final_model_path)
    print("Final model saved.")

def check_checkpoint_path(checkpoint_path):
    """Verify if the checkpoint path exists and which format is used."""
    if not os.path.exists(checkpoint_path):
        return f"Warning: Checkpoint path {checkpoint_path} does not exist"

    pytorch_model_path = os.path.join(checkpoint_path, "pytorch_model.bin")
    safetensors_model_path = os.path.join(checkpoint_path, "model.safetensors")

    if os.path.exists(pytorch_model_path):
        return f"Found PyTorch checkpoint at {pytorch_model_path}"
    elif os.path.exists(safetensors_model_path):
        return f"Found safetensors checkpoint at {safetensors_model_path}"
    else:
        return f"Warning: No model file found in {checkpoint_path}"


def load_model(model_name="bert-base-uncased", remove_ln=False, grad_acc_steps=1, momentum=0.1, base_model_name=None):
    """Load BERT model, optionally replacing LayerNorms with FakeLayerNorm.
    
    Args:
        model_name: Path to model (local directory or HuggingFace model name)
        remove_ln: Whether to replace LayerNorms with FakeLayerNorm
        grad_acc_steps: Gradient accumulation steps
        momentum: Momentum for FakeLayerNorm
        base_model_name: Base model name for std_dict lookup (if None, uses model_name)
                        Use this when loading fine-tuned models - pass base model name
                        (e.g., "bert-base-uncased") for std_dict lookup
    """
    from transformers import BertForSequenceClassification
    import os
    
    # Check if model_name is a local path
    is_local_path = os.path.isdir(model_name)
    
    # Determine base model name for std_dict lookup
    if base_model_name is None:
        base_model_name = model_name
    
    # Load model (from local path or HuggingFace)
    if is_local_path:
        print(f"Loading fine-tuned model from local path: {model_name}")
        model = BertForSequenceClassification.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
        )
    else:
        print(f"Loading model from HuggingFace: {model_name}")
        model = BertForSequenceClassification.from_pretrained(
            model_name,
            cache_dir=f"{model_name}_cache",
            torch_dtype=torch.bfloat16,
            use_safetensors=True,
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Model moved to device: {device}")

    if remove_ln:
        # Replace all LayerNorm instances with FakeLayerNorm
        # Use base_model_name for std_dict lookup (std_dict is based on architecture)
        std_dict = std_dicts.get(base_model_name, {}).get("std_dict", {})
        std_cls_dict = std_dicts.get(base_model_name, {}).get("std_cls_dict", {})
        
        if not std_dict:
            print(f"Warning: No std_dict found for {base_model_name}. Using defaults.")
            print("Run generate_bert_std_dict.py first to generate std_dict values.")
        
        replace_layernorm_with_fake_layernorm(
            model, std_dict, std_cls_dict, 
            grad_acc_steps=grad_acc_steps, momentum=momentum
        )
    
    return model

'''
python train_norm_layer_removal.py
--model_path="fabriceyhc/bert-base-uncased-imdb"
--base_model_name="brian"
--mode="without_ln"
--config="bert-base"
--output_dir="results/"


python train_norm_layer_removal.py --model_path="fabriceyhc/bert-base-uncased-imdb" --base_model_name="brian" --mode="without_ln" --config="bert-base" --output_dir="results/"


fabriceyhc


'''
def main():
    parser = argparse.ArgumentParser(
        description="Finetune model with or without layer normalization"
    )

    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Path to fine-tuned model (local directory) or HuggingFace model name. "
            "If not provided, uses model_name from config.",
    )
    parser.add_argument(
        "--train_path",
        type=str,
        help="Path to training dataset JSON file"

    )

    parser.add_argument(
        "--test_path",
        type=str,
        help="Path to test dataset JSON file"

    )
    parser.add_argument(
        "--base_model_name",
        type=str,
        default="bert-base-uncased",
        help="Base model name for std_dict lookup (e.g., 'bert-base-uncased'). "
            "Use this when loading fine-tuned models.",
    )
    parser.add_argument(
        "--mode",
        choices=["with_ln", "without_ln"],
        default="without_ln",
        help="Finetuning mode",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Training configuration to use",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        required=False,
        help="Checkpoint to resume from",
    )
    parser.add_argument(
        "--checkpoint_step", 
        type=int,
        help="Step number at which to save a checkpoint",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory for saving checkpoints (default: results/{model_name}/{timestamp})"
    )
    args = parser.parse_args()
    if args.config is None:
        print("Error: --config is required")
        print(f"Available configs: {list(FINETUNE_CONFIGS.keys())}")
        return
    if args.config not in FINETUNE_CONFIGS:
        print(f"Error: Config '{args.config}' not found")
        return

    config = FINETUNE_CONFIGS[args.config]


    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        print(f"Multiple GPUs detected ({torch.cuda.device_count()}). Forcing single GPU usage.")
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    
    
    model_name = args.model_path if args.model_path else config.model_name

    print(args.test_path)
    tokenized, data_collator = prepare_dataset(model_name, train_path=args.train_path, test_path=args.test_path)
    print("Preparing Pile-apollo evaluation dataset...")
    pile_eval_dataset = None
    if os.environ.get("EVAL", "0") == "1":
        processed_examples, pile_tokenizer = preprocess_pile_dataset(
            "pile-apollo", model_name, num_samples=config.num_eval_samples
        )
        
        pile_eval_dataset = convert_for_trainer(
            processed_examples, 
            pile_tokenizer,
            model_name=model_name,
            num_samples=config.num_eval_samples
        )
    print("what: ", args.output_dir)
    if args.output_dir:
        output_dir = f"{args.output_dir}/{datetime.now().strftime('%Y-%m-%d-%H-%M-%S')}"
    else:
        output_dir = f"/home/bmkim2/ibp_huggingface/validation_fine_tune/{datetime.now().strftime('%Y-%m-%d-%H-%M-%S')}"
    os.makedirs(output_dir, exist_ok=True)
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        bf16=True,
        resume_from_checkpoint=args.resume_from_checkpoint,
        save_safetensors=True,  # Always use .bin format
        max_steps=config.max_steps,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        gradient_checkpointing=config.gradient_checkpointing,
        warmup_steps=config.warmup_steps,
        weight_decay=config.weight_decay,
        learning_rate=config.learning_rate,
        max_grad_norm=1.0,
        logging_dir="./logs",
        prediction_loss_only=False,
        lr_scheduler_type=config.lr_scheduler_type,
        lr_scheduler_kwargs=config.lr_scheduler_kwargs,
        report_to="wandb" if _USE_WANDB else "none",
        run_name=f"{args.config}-{args.mode}",
        logging_steps=1,
        logging_first_step=True,
        remove_unused_columns=False,
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        dataloader_prefetch_factor=2,
        dataloader_persistent_workers=True,
        save_steps=config.save_steps,
        save_total_limit=12,
        eval_accumulation_steps=1,
        eval_strategy="no",
        eval_steps=config.eval_steps,
        load_best_model_at_end=False,
    )

    # Check if the checkpoint exists and print info
    if args.resume_from_checkpoint:
        checkpoint_message = check_checkpoint_path(args.resume_from_checkpoint)
        print(checkpoint_message)
    
    # Initialize model
    model = load_model(
        model_name=model_name,  # Use the resolved model_name
        remove_ln=args.mode == "without_ln", 
        grad_acc_steps=config.gradient_accumulation_steps, 
        momentum=config.momentum,
        base_model_name=args.base_model_name  # Add this
    )    
    print("Begin training")
    print(model)
    print(training_args)
    pprint(config)
    
    # Pass the pile_eval_dataset to the appropriate training function
    finetune(
        model,
        training_args,
        tokenized,
        data_collator,
        config,
        pile_eval_dataset,
        remove_ln=args.mode == "without_ln",
        checkpoint_step=args.checkpoint_step
    )

if __name__ == "__main__":
    main()