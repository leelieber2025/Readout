"""Patch Kokoro v1.0 ONNX so it runs on onnxruntime's DirectML EP.

DirectML fails (80070057) on the three depthwise 1-D ConvTranspose upsample
nodes (group=C, kernel 3, stride 2, pads 1/1, output_padding 1), e.g.
'/N.1/pool/ConvTranspose'. For that exact configuration the op reduces to

    y[2j]   = w1*x[j]                + b
    y[2j+1] = w2*x[j] + w0*x[j+1]    + b      (x[L] = 0)

so each such node is replaced by Mul/Add/Slice/Pad/Unsqueeze/Concat/Reshape,
which is numerically equivalent (same multiply-adds) and DML-friendly.
Other ConvTranspose nodes are left untouched.

Usage:  patched = patch_kokoro_for_dml(open("kokoro-v1.0.onnx","rb").read())
Requires only the `onnx` package (and numpy, which onnx depends on).
"""
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto


def _attrs(node):
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def patch_kokoro_for_dml(model_bytes: bytes) -> bytes:
    m = onnx.load_from_string(model_bytes)
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    new_nodes, new_inits = [], []
    replaced = 0
    shared = {}
    used_prefixes: set[str] = set()

    def _collect_inputs(graph, out: set[str]) -> None:
        for output in graph.output:
            out.add(output.name)
        for node in graph.node:
            out.update(node.input)
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH and attr.g is not None:
                    _collect_inputs(attr.g, out)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for sub in attr.graphs:
                        _collect_inputs(sub, out)

    def const(name, arr):
        if name not in shared:
            t = numpy_helper.from_array(np.asarray(arr), name)
            new_inits.append(t)
            shared[name] = name
        return name

    i64 = lambda v: np.array(v, dtype=np.int64)
    for node in g.node:
        a = _attrs(node)
        ok = (node.op_type == "ConvTranspose"
              and a.get("kernel_shape") == [3] and a.get("strides") == [2]
              and a.get("pads") == [1, 1] and a.get("output_padding") == [1]
              and a.get("dilations", [1]) == [1]
              and a.get("output_shape") is None
              and a.get("auto_pad", b"NOTSET") in (b"NOTSET", "NOTSET")
              and len(node.input) >= 2 and node.input[1] in inits
              and (len(node.input) < 3 or not node.input[2] or node.input[2] in inits))
        if ok:
            W = numpy_helper.to_array(inits[node.input[1]])  # [C,1,3]
            C = W.shape[0]
            ok = W.shape == (C, 1, 3) and a.get("group") == C
        if not ok:
            new_nodes.append(node)
            continue
        replaced += 1
        p = node.name.replace("/", "_").strip("_") + "_dml"
        if p in used_prefixes or p == "_dml":
            p = f"{p}_{replaced}"
        used_prefixes.add(p)
        x, y = node.input[0], node.output[0]
        dt = W.dtype
        w0 = const(p + "_w0", W[:, 0, 0].reshape(1, C, 1))
        w1 = const(p + "_w1", W[:, 0, 1].reshape(1, C, 1))
        w2 = const(p + "_w2", W[:, 0, 2].reshape(1, C, 1))
        if len(node.input) >= 3 and node.input[2]:
            B = numpy_helper.to_array(inits[node.input[2]]).reshape(1, C, 1)
        else:
            B = np.zeros((1, C, 1), dt)
        b = const(p + "_b", B.astype(dt))
        s1 = const("kdml_i64_1", i64([1]))
        sbig = const("kdml_i64_big", i64([2**62]))
        ax2 = const("kdml_i64_ax2", i64([2]))
        ax3 = const("kdml_i64_ax3", i64([3]))
        padend = const("kdml_pad_end1", i64([0, 0, 0, 0, 0, 1]))
        rshape = const("kdml_reshape_00m1", i64([0, 0, -1]))
        N = lambda op, ins, outs, **kw: new_nodes.append(
            helper.make_node(op, ins, outs, name=p + "/" + outs[0].split("/")[-1], **kw))
        N("Mul", [x, w1], [p + "/xe"])
        N("Add", [p + "/xe", b], [p + "/even"])
        N("Slice", [x, s1, sbig, ax2], [p + "/xs"])
        N("Pad", [p + "/xs", padend], [p + "/xn"], mode="constant")
        N("Mul", [x, w2], [p + "/xo2"])
        N("Mul", [p + "/xn", w0], [p + "/xo0"])
        N("Add", [p + "/xo2", p + "/xo0"], [p + "/xo"])
        N("Add", [p + "/xo", b], [p + "/odd"])
        N("Unsqueeze", [p + "/even", ax3], [p + "/e4"])
        N("Unsqueeze", [p + "/odd", ax3], [p + "/o4"])
        N("Concat", [p + "/e4", p + "/o4"], [p + "/eo"], axis=3)
        N("Reshape", [p + "/eo", rshape], [y])
    if replaced == 0:
        raise ValueError("no matching depthwise ConvTranspose nodes found")
    del g.node[:]
    g.node.extend(new_nodes)
    g.initializer.extend(new_inits)
    # drop now-unused ConvTranspose weights
    used: set[str] = set()
    _collect_inputs(g, used)
    keep = [t for t in g.initializer if t.name in used]
    del g.initializer[:]
    g.initializer.extend(keep)
    # clear stale shape info for safety
    del g.value_info[:]
    return m.SerializeToString()


if __name__ == "__main__":
    import sys, hashlib
    src, dst = sys.argv[1], sys.argv[2]
    out = patch_kokoro_for_dml(open(src, "rb").read())
    open(dst, "wb").write(out)
    print(dst, len(out), hashlib.sha256(out).hexdigest())
