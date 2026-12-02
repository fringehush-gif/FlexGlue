"""Tiny valid matcher graph with two early-stop stages."""


def fixture_model(payload_elements=1):
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    inits = [
        numpy_helper.from_array(np.full(payload_elements, value, np.float32), name)
        for name, value in (("weight2", 0.2), ("weight4", 0.3), ("weight_final", 0.4))
    ]
    nodes = [
        helper.make_node("ReduceMean", ["weight2"], ["covisibility_score_layer2"]),
        helper.make_node("ReduceMean", ["weight4"], ["covisibility_score_layer4"]),
        helper.make_node("Shape", ["kpts0"], ["shape"], start=0, end=2),
        helper.make_node(
            "ConstantOfShape",
            ["shape"],
            ["matches0"],
            value=helper.make_tensor("v", TensorProto.INT64, [1], [-1]),
        ),
        helper.make_node(
            "ConstantOfShape",
            ["shape"],
            ["mscores0"],
            value=helper.make_tensor("v", TensorProto.FLOAT, [1], [0.0]),
        ),
        helper.make_node("ReduceMean", ["weight_final"], ["covisibility_score"]),
    ]
    graph = helper.make_graph(
        nodes,
        "fixture",
        [
            helper.make_tensor_value_info("kpts0", TensorProto.FLOAT, [1, 3, 2]),
            helper.make_tensor_value_info("min_covisibility", TensorProto.FLOAT, []),
        ],
        [
            helper.make_tensor_value_info("matches0", TensorProto.INT64, [1, 3]),
            helper.make_tensor_value_info("mscores0", TensorProto.FLOAT, [1, 3]),
            helper.make_tensor_value_info("covisibility_score", TensorProto.FLOAT, [1]),
            helper.make_tensor_value_info(
                "covisibility_score_layer2", TensorProto.FLOAT, [1]
            ),
            helper.make_tensor_value_info(
                "covisibility_score_layer4", TensorProto.FLOAT, [1]
            ),
        ],
        initializer=inits,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
