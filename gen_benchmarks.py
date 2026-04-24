"""
Generate ONNX benchmark models for IREE subview analysis.

Each model exercises a different workload pattern. After running this script,
use the Makefile (or iree-compile directly) to compile and dump the
post-bufferization MLIR containing memref.subview ops.

Requirements:
    pip install onnx iree-base-compiler iree-base-runtime
"""

import onnx
from onnx import helper, TensorProto, numpy_helper
import numpy as np

np.random.seed(42)


def save(model, name):
    onnx.checker.check_model(model)
    onnx.save(model, f"{name}.onnx")
    print(f"  {name}.onnx")


def make_model(nodes, name, inputs, outputs, inits):
    graph = helper.make_graph(nodes, name, inputs, outputs, initializer=inits)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


# ---------------------------------------------------------------------------
# 1. matmul  (already hand-written as matmul.mlir — included for completeness)
#    1024x1024 matmul.  Produces 2 subviews after IREE bufferization.
# ---------------------------------------------------------------------------
def gen_matmul():
    # This one is kept as raw MLIR (matmul.mlir) since it needs no weights.
    pass


# ---------------------------------------------------------------------------
# 2. polybench_2mm
#    D = alpha * A * B * C + beta * E   (classic Polybench 2MM kernel)
#    All matrices 1024x1024.  Produces 6 subviews.
# ---------------------------------------------------------------------------
def gen_polybench_2mm():
    NI, NJ, NK, NL = 1024, 1024, 1024, 1024
    nodes, inits = [], []

    for name, shape in [("B", (NK, NJ)), ("C", (NJ, NL)), ("E", (NI, NL))]:
        inits.append(numpy_helper.from_array(
            np.random.randn(*shape).astype(np.float32), name=name))
    inits.append(numpy_helper.from_array(np.float32(1.5), name="alpha"))
    inits.append(numpy_helper.from_array(np.float32(1.2), name="beta"))

    nodes += [
        helper.make_node("MatMul", ["A", "B"], ["AB"]),
        helper.make_node("MatMul", ["AB", "C"], ["ABC"]),
        helper.make_node("Mul", ["ABC", "alpha"], ["alphaABC"]),
        helper.make_node("Mul", ["E", "beta"], ["betaE"]),
        helper.make_node("Add", ["alphaABC", "betaE"], ["output"]),
    ]

    model = make_model(nodes, "polybench_2mm",
        [helper.make_tensor_value_info("A", TensorProto.FLOAT, [NI, NK])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [NI, NL])],
        inits)
    save(model, "polybench_2mm")


# ---------------------------------------------------------------------------
# 3. batched_matmul
#    Three chained batched matmuls: [32,512,512] x [32,512,512], with Relu.
#    Produces 4 subviews.
# ---------------------------------------------------------------------------
def gen_batched_matmul():
    B, M, K, N = 32, 512, 512, 512
    nodes, inits = [], []

    for i in range(3):
        inits.append(numpy_helper.from_array(
            np.random.randn(B, K, N).astype(np.float32), name=f"W{i}"))

    nodes += [
        helper.make_node("MatMul", ["input", "W0"], ["mm0"]),
        helper.make_node("Relu", ["mm0"], ["r0"]),
        helper.make_node("MatMul", ["r0", "W1"], ["mm1"]),
        helper.make_node("Relu", ["mm1"], ["r1"]),
        helper.make_node("MatMul", ["r1", "W2"], ["output"]),
    ]

    model = make_model(nodes, "batched_matmul",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [B, M, K])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [B, M, N])],
        inits)
    save(model, "batched_matmul")


# ---------------------------------------------------------------------------
# 4. bert_block
#    One transformer encoder block: multi-head attention + FFN.
#    seq=128, hidden=768, heads=12, head_dim=64, ffn=3072.
#    Produces 20 subviews.
# ---------------------------------------------------------------------------
def gen_bert_block():
    SEQ, H, NHEAD, HDIM, FFN = 128, 768, 12, 64, 3072
    nodes, inits = [], []

    def param(name, shape):
        # divide before astype to avoid numpy upcasting back to float64
        arr = (np.random.randn(*shape) / float(np.sqrt(shape[-1]))).astype(np.float32)
        inits.append(numpy_helper.from_array(arr, name=name))

    def gemm(inp, w, b, out):
        nodes.append(helper.make_node("Gemm", [inp, w, b], [out], transB=1))

    # QKV projections
    for tag, w, b in [("q", "wq", "bq"), ("k", "wk", "bk"), ("v", "wv", "bv")]:
        param(w, (H, H))
        param(b, (H,))
        gemm("input", w, b, tag + "0")

    # Reshape + transpose each of Q, K, V to [NHEAD, SEQ, HDIM]
    for tag in ["q", "k", "v"]:
        sn = tag + "_shape"
        inits.append(numpy_helper.from_array(
            np.array([SEQ, NHEAD, HDIM], dtype=np.int64), name=sn))
        nodes.append(helper.make_node("Reshape", [tag + "0", sn], [tag + "_r"]))
        nodes.append(helper.make_node("Transpose", [tag + "_r"], [tag + "_t"], perm=[1, 0, 2]))

    # Attention: Q * K^T -> softmax -> * V
    nodes.append(helper.make_node("Transpose", ["k_t"], ["k_t2"], perm=[0, 2, 1]))
    nodes.append(helper.make_node("MatMul", ["q_t", "k_t2"], ["attn_raw"]))
    inits.append(numpy_helper.from_array(np.float32(1.0 / np.sqrt(HDIM)), name="scale"))
    nodes.append(helper.make_node("Mul", ["attn_raw", "scale"], ["attn_scaled"]))
    nodes.append(helper.make_node("Softmax", ["attn_scaled"], ["attn_prob"], axis=2))
    nodes.append(helper.make_node("MatMul", ["attn_prob", "v_t"], ["ctx_t"]))

    # Reshape back to [SEQ, H]
    nodes.append(helper.make_node("Transpose", ["ctx_t"], ["ctx_r"], perm=[1, 0, 2]))
    inits.append(numpy_helper.from_array(
        np.array([SEQ, H], dtype=np.int64), name="ctx_shape"))
    nodes.append(helper.make_node("Reshape", ["ctx_r", "ctx_shape"], ["ctx"]))

    # Output projection + residual
    param("wo", (H, H))
    param("bob", (H,))
    gemm("ctx", "wo", "bob", "attn_out")
    nodes.append(helper.make_node("Add", ["attn_out", "input"], ["res1"]))

    # FFN: H -> FFN -> H
    param("wff1", (FFN, H))
    param("bff1", (FFN,))
    param("wff2", (H, FFN))
    param("bff2", (H,))
    gemm("res1", "wff1", "bff1", "ff1_pre")
    nodes.append(helper.make_node("Relu", ["ff1_pre"], ["ff1"]))
    gemm("ff1", "wff2", "bff2", "output")

    model = make_model(nodes, "bert_block",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [SEQ, H])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [SEQ, H])],
        inits)
    save(model, "bert_block")


# ---------------------------------------------------------------------------
# 5. resnet_like
#    ResNet-style CNN: stem + 4 stages (3/4/6/3 blocks of 3x3 convs,
#    64->128->256->512 channels), GlobalAvgPool, FC.  224x224 input.
#    Produces 171 subviews — the densest of the set.
# ---------------------------------------------------------------------------
def gen_resnet_like():
    nodes, inits = [], []

    def conv_relu(inp, out_ch, in_ch, ksize, stride, pad, name):
        w = (np.random.randn(out_ch, in_ch, ksize, ksize) / np.sqrt(in_ch * ksize * ksize)).astype(np.float32)
        b = np.zeros(out_ch, dtype=np.float32)
        inits.append(numpy_helper.from_array(w, name=name + "_w"))
        inits.append(numpy_helper.from_array(b, name=name + "_b"))
        nodes.append(helper.make_node("Conv",
            [inp, name + "_w", name + "_b"], [name + "_c"],
            kernel_shape=[ksize, ksize],
            strides=[stride, stride],
            pads=[pad] * 4))
        nodes.append(helper.make_node("Relu", [name + "_c"], [name + "_r"]))
        return name + "_r"

    # Stem: 3->64, 7x7, stride 2; MaxPool stride 2
    x = conv_relu("input", 64, 3, 7, 2, 3, "stem")
    nodes.append(helper.make_node("MaxPool", [x], ["mp0"],
        kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]))
    x = "mp0"

    # 4 stages: (in_ch, out_ch, first_stride, num_blocks)
    stages = [
        (64,  64,  1, 3),
        (64,  128, 2, 4),
        (128, 256, 2, 6),
        (256, 512, 2, 3),
    ]
    for si, (in_ch, out_ch, stride, nblocks) in enumerate(stages):
        for bi in range(nblocks):
            ic = in_ch if bi == 0 else out_ch
            st = stride if bi == 0 else 1
            x = conv_relu(x, out_ch, ic,     3, st, 1, f"s{si+1}b{bi}a")
            x = conv_relu(x, out_ch, out_ch, 3, 1,  1, f"s{si+1}b{bi}b")

    # Head: GlobalAvgPool -> Flatten -> FC
    nodes.append(helper.make_node("GlobalAveragePool", [x], ["gap"]))
    nodes.append(helper.make_node("Flatten", ["gap"], ["flat"], axis=1))
    fc_w = (np.random.randn(1000, 512) / np.sqrt(512)).astype(np.float32)
    fc_b = np.zeros(1000, dtype=np.float32)
    inits.append(numpy_helper.from_array(fc_w, name="fc_w"))
    inits.append(numpy_helper.from_array(fc_b, name="fc_b"))
    nodes.append(helper.make_node("Gemm", ["flat", "fc_w", "fc_b"], ["output"], transB=1))

    model = make_model(nodes, "resnet_like",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1000])],
        inits)
    save(model, "resnet_like")


if __name__ == "__main__":
    print("Generating ONNX models...")
    gen_polybench_2mm()
    gen_batched_matmul()
    gen_bert_block()
    gen_resnet_like()
    print("Done. matmul.mlir is hand-written (no generation needed).")
