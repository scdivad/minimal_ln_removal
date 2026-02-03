from train_norm_layer_removal import load_model, FakeLayerNorm  # Add FakeLayerNorm to import
from std_dicts import std_dicts
import torch
from safetensors.torch import load_file

checkpoint_path = "/home/davidsc2/FOCAL/ctlm/pulled/ibp_huggingface/safe/artifacts/last4-agnews-checkpoint-1000:v0"

# Option 1: Use load_model with remove_ln=True, then reload state_dict
model = load_model(
    model_name=checkpoint_path,
    remove_ln=True,  # This replaces LayerNorm with FakeLayerNorm
    grad_acc_steps=1,
    momentum=0.1,
    base_model_name="bert-base-uncased",
)

# After replacement, reload the state_dict to get the FakeLayerNorm buffers
print("Reloading state_dict to restore FakeLayerNorm buffers...")
state_dict = load_file(f"{checkpoint_path}/model.safetensors")
missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)

# Print any mismatches (this is expected - some keys might not match)
if missing_keys:
    print(f"\nMissing keys (expected for FakeLayerNorm): {len(missing_keys)}")
    print("Sample:", missing_keys[:5])
if unexpected_keys:
    print(f"\nUnexpected keys: {len(unexpected_keys)}")
    print("Sample:", unexpected_keys[:5])

# Now verify
print("\n" + "="*60)
print("Verification:")
print("="*60)
attn_ln = model.bert.encoder.layer[0].attention.output.LayerNorm
output_ln = model.bert.encoder.layer[0].output.LayerNorm

print(f"Attention LayerNorm type: {type(attn_ln).__name__}")
print(f"Is FakeLayerNorm: {isinstance(attn_ln, FakeLayerNorm)}")
if isinstance(attn_ln, FakeLayerNorm):
    print(f"  is_fake_prop: {attn_ln.is_fake_prop}")
    print(f"  real_average_std: {attn_ln.real_average_std_prop:.4f}")
    print(f"  real_cls_std: {attn_ln.real_cls_std_prop:.4f}")

print(f"\nOutput LayerNorm type: {type(output_ln).__name__}")
print(f"Is FakeLayerNorm: {isinstance(output_ln, FakeLayerNorm)}")
if isinstance(output_ln, FakeLayerNorm):
    print(f"  is_fake_prop: {output_ln.is_fake_prop}")
    print(f"  real_average_std: {output_ln.real_average_std_prop:.4f}")
    print(f"  real_cls_std: {output_ln.real_cls_std_prop:.4f}")

# Check all layers
print("\n" + "="*60)
print("All layers:")
print("="*60)
for i in range(len(model.bert.encoder.layer)):
    attn_ln = model.bert.encoder.layer[i].attention.output.LayerNorm
    output_ln = model.bert.encoder.layer[i].output.LayerNorm
    if isinstance(attn_ln, FakeLayerNorm):
        print(f"Layer {i}: Attn is_fake={attn_ln.is_fake_prop}, Output is_fake={output_ln.is_fake_prop}")
    else:
        print(f"Layer {i}: Not FakeLayerNorm!")
        