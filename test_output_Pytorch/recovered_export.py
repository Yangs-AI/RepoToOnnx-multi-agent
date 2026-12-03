import ast
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(r'D:\ComputationalGraphExtractor\test_repos\pytorch_tutorials_onnx')
OUT = Path(r'D:\ComputationalGraphExtractor\test_output\scout_20261201_133110_218366\image_classifier_model.onnx')
SOURCE = ROOT / 'beginner_source/onnx/export_simple_model_to_onnx_tutorial.py'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SOURCE.parent))


def load_original_class():
    tree = ast.parse(SOURCE.read_text(encoding='utf-8-sig'), filename=str(SOURCE))
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'ImageClassifierModel']
    if len(classes) != 1:
        raise RuntimeError('Expected exactly one original ImageClassifierModel definition')
    # Execute the original class only; the tutorial module otherwise exports to a hardcoded path.
    module = ast.Module(body=classes, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {'__name__': 'recovered_original_model', '__file__': str(SOURCE), 'torch': torch, 'nn': nn, 'F': F}
    exec(compile(module, str(SOURCE), 'exec'), namespace)
    return namespace['ImageClassifierModel']


def make_cases():
    generator = torch.Generator(device='cpu').manual_seed(20261202)
    shape = (1, 1, 32, 32)
    ramp = torch.linspace(-1.0, 1.0, 32, dtype=torch.float32)
    rows = torch.arange(32).view(32, 1)
    cols = torch.arange(32).view(1, 32)
    checker = ((rows + cols) % 2).to(torch.float32) * 2 - 1
    impulses = torch.zeros(shape, dtype=torch.float32)
    impulses[0, 0, 0, 0] = 1.0
    impulses[0, 0, 16, 16] = -1.0
    impulses[0, 0, 31, 31] = 0.5
    return [
        torch.randn(shape, generator=generator),
        0.01 * torch.randn(shape, generator=generator),
        3.0 * torch.randn(shape, generator=generator),
        torch.rand(shape, generator=generator),
        -torch.rand(shape, generator=generator),
        torch.zeros(shape),
        torch.ones(shape),
        -torch.ones(shape),
        ramp.view(1, 1, 1, 32).expand(shape).contiguous(),
        ramp.view(1, 1, 32, 1).expand(shape).contiguous(),
        checker.reshape(shape),
        impulses,
    ]


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20261201)
    torch.set_default_dtype(torch.float32)
    model = load_original_class()().cpu().eval()
    cases = make_cases()
    # Reference outputs come exclusively from the same original PyTorch instance.
    with torch.no_grad():
        references = [model(x).detach().cpu().numpy().copy() for x in cases]
        program = torch.onnx.export(
            model, (cases[0],), dynamo=True,
            input_names=['x'], output_names=['y'],
        )
    if program is None:
        raise RuntimeError('Expected the Dynamo exporter to return an ONNXProgram')
    program.save(str(OUT))
    graph = onnx.load(str(OUT))
    onnx.checker.check_model(graph)
    initializer_names = {value.name for value in graph.graph.initializer}
    input_names = [value.name for value in graph.graph.input if value.name not in initializer_names]
    output_names = [value.name for value in graph.graph.output]
    if len(input_names) != 1 or len(output_names) != 1:
        raise RuntimeError(f'Unexpected ONNX interface: {input_names}, {output_names}')
    arrays = {}
    for index, (x, y) in enumerate(zip(cases, references)):
        arrays[f'case{index}:input:{input_names[0]}'] = x.detach().cpu().numpy().copy()
        arrays[f'case{index}:output:{output_names[0]}'] = y
    validation_path = OUT.with_suffix('.validation.npz')
    np.savez(str(validation_path), **arrays)
    print(f'Saved {OUT} and {validation_path}; {len(cases)} PyTorch reference cases')


if __name__ == '__main__':
    main()
