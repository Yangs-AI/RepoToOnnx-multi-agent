"""采用 Younger ONNX2IR 的节点分类和端口连接设计，输出独立的 node-link JSON。"""

import json
import sys
from pathlib import Path

import networkx as nx
import onnx
from google.protobuf.json_format import MessageToDict
from onnx.inliner import inline_local_functions


def tensor_metadata(tensor):
    return {"name": tensor.name, "data_type": tensor.data_type, "dims": list(tensor.dims)}


def graph_to_dag(graph, outer_names=frozenset(), depth=0):
    dag = nx.DiGraph(name=graph.name, depth=depth)
    initializers = {t.name: tensor_metadata(t) for t in graph.initializer}
    for t in graph.sparse_initializer:
        initializers[t.values.name] = {"dims": list(t.dims), "values": tensor_metadata(t.values), "indices": tensor_metadata(t.indices)}
    dag.graph.update(
        graph_inputs={v.name: MessageToDict(v) for v in graph.input},
        graph_outputs={v.name: MessageToDict(v) for v in graph.output},
        graph_dataflows={v.name: MessageToDict(v) for v in graph.value_info},
        graph_initializers=initializers,
    )
    producers = {}
    for index, value in enumerate(graph.input):
        key = f"input-{index}"
        dag.add_node(key, node_type="input", node_name=value.name, node_attr={})
        producers[value.name] = (key, 0)
    for index, node in enumerate(graph.node):
        key = f"operator-{index}"
        dag.add_node(key, node_type="operator", node_name=node.name, node_attr={
            "op_type": node.op_type, "domain": node.domain,
            "operands": list(node.input), "results": list(node.output), "attributes": {},
        })
        for port, name in enumerate(node.output):
            if name:
                producers[name] = (key, port)
    visible = set(producers) | set(initializers) | set(outer_names)

    def connect(name, target, port):
        if not name:
            return
        if name not in producers:
            if name in initializers:
                return
            if name not in outer_names:
                raise ValueError(f"图 {graph.name} 中找不到张量来源：{name}")
            key = f"outer-{len(producers)}"
            dag.add_node(key, node_type="outer", node_name=name, node_attr={})
            producers[name] = (key, 0)
        source, output_port = producers[name]
        if not dag.has_edge(source, target):
            dag.add_edge(source, target, connections=[], tensors=[])
        dag.edges[source, target]["connections"].append([output_port, port])
        dag.edges[source, target]["tensors"].append(name)

    for index, node in enumerate(graph.node):
        key = f"operator-{index}"
        captures = set()
        attributes = dag.nodes[key]["node_attr"]["attributes"]
        for attr in node.attribute:
            if attr.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS):
                graphs = [attr.g] if attr.type == onnx.AttributeProto.GRAPH else attr.graphs
                children = []
                for child in graphs:
                    subgraph = graph_to_dag(child, visible, depth + 1)
                    captures.update(data["node_name"] for _, data in subgraph.nodes(data=True) if data["node_type"] == "outer")
                    children.append(nx.node_link_data(subgraph, edges="edges"))
                value = children[0] if attr.type == onnx.AttributeProto.GRAPH else children
            elif attr.type == onnx.AttributeProto.TENSOR:
                value = tensor_metadata(attr.t)
            elif attr.type == onnx.AttributeProto.TENSORS:
                value = [tensor_metadata(t) for t in attr.tensors]
            elif attr.type in (onnx.AttributeProto.SPARSE_TENSOR, onnx.AttributeProto.SPARSE_TENSORS):
                tensors = [attr.sparse_tensor] if attr.type == onnx.AttributeProto.SPARSE_TENSOR else attr.sparse_tensors
                value = [{"dims": list(t.dims), "values": tensor_metadata(t.values), "indices": tensor_metadata(t.indices)} for t in tensors]
            else:
                value = MessageToDict(attr)
            attributes[attr.name] = {"type": attr.type, "value": value}
        for port, name in enumerate(node.input):
            connect(name, key, port)
        dag.nodes[key]["node_attr"]["captures"] = sorted(captures)
        for name in sorted(captures):
            connect(name, key, None)
    for index, value in enumerate(graph.output):
        key = f"output-{index}"
        dag.add_node(key, node_type="output", node_name=value.name, node_attr={"tensor": value.name})
        connect(value.name, key, 0)
    if not nx.is_directed_acyclic_graph(dag):
        raise ValueError(f"转换结果存在环：{graph.name}")
    return dag


def export_dag(onnx_path: Path):
    model = onnx.load(onnx_path, load_external_data=False)
    model = inline_local_functions(model)
    model = onnx.shape_inference.infer_shapes(model)
    dag = graph_to_dag(model.graph)
    dag.graph.update(ir_version=model.ir_version, opset_import={v.domain: v.version for v in model.opset_import}, tensor_values_included=False)
    path = onnx_path.with_suffix(".dag.json")
    path.write_text(json.dumps(nx.node_link_data(dag, edges="edges"), ensure_ascii=False, indent=2), encoding="utf-8")
    return {"dag_path": str(path), "node_count": dag.number_of_nodes(), "edge_count": dag.number_of_edges()}


if __name__ == "__main__":
    print(json.dumps(export_dag(Path(sys.argv[1])), ensure_ascii=False))
