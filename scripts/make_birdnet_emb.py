"""Build BirdNET ONNX with an extra penultimate embedding output, then verify shapes."""
import onnx
from onnx import helper

SRC = "models/birdnet_v24_fp32.onnx"
DST = "models/birdnet_v24_fp32_emb.onnx"
TENSOR = "model/GLOBAL_AVG_POOL/Mean_Squeeze__1650:0"

m = onnx.load(SRC)
vi = helper.make_tensor_value_info("penultimate", onnx.TensorProto.FLOAT, ["batch", 1024])
m.graph.output.append(vi)
# rename tensor to the new output name so the graph exposes it
for n in m.graph.node:
    for i, o in enumerate(n.output):
        if o == TENSOR:
            n.output[i] = "penultimate"
    for i, i_ in enumerate(n.input):
        if i_ == TENSOR:
            n.input[i] = "penultimate"
onnx.save(m, DST)
print("saved", DST, "outputs:", [o.name for o in m.graph.output])
