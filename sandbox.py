import onnx
from onnx import numpy_helper

onnx_model = onnx.load("temp_bert_verify.onnx")

print("All initializers with 'LayerNorm' and 'buffer':")
print("=" * 60)

found_any = False
for init in onnx_model.graph.initializer:
    if "LayerNorm" in init.name and "buffer" in init.name:
        found_any = True
        arr = numpy_helper.to_array(init)
        print(f"\n{init.name}")
        print(f"  Shape: {arr.shape}")
        print(f"  Mean: {arr.mean():.6f}")
        print(f"  Std: {arr.std():.6f}")
        print(f"  Sample values: {arr.flat[:10]}")

if not found_any:
    print("\n❌ No LayerNorm buffers found!")
    print("\nSearching for ANY initializer with 'layer.10':")
    for init in onnx_model.graph.initializer:
        if "layer.10" in init.name and "LayerNorm" in init.name:
            arr = numpy_helper.to_array(init)
            print(f"\n{init.name}: shape={arr.shape}, mean={arr.mean():.6f}")

print("\n" + "=" * 60)
print("\nAll unique initializer name patterns:")
ln_names = set()
for init in onnx_model.graph.initializer:
    if "layer.10" in init.name and "LayerNorm" in init.name:
        # Extract the suffix after LayerNorm
        parts = init.name.split("LayerNorm")
        if len(parts) > 1:
            ln_names.add("LayerNorm" + parts[1])

for name in sorted(ln_names):
    print(f"  {name}")