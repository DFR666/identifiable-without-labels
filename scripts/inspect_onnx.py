"""Inspect ONNX graph tails and runtime providers."""
import onnxruntime as ort

print("providers:", ort.get_available_providers())
import onnx

for path in ["models/birdnet_v24_fp32.onnx", "models/perch_v2_no_dft.onnx"]:
    m = onnx.load(path)
    print("=" * 20, path, "nodes:", len(m.graph.node))
    for n in m.graph.node[-10:]:
        print(" ", n.op_type, n.name, list(n.input), "->", list(n.output))
    for o in m.graph.output:
        print("  OUT", o.name, [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim])
