import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


RTOL = 1e-4
ATOL = 1e-5


def validate_onnx(onnx_path: Path):
    onnx.checker.check_model(str(onnx_path), full_check=True)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_names = [item.name for item in session.get_inputs()]
    output_info = session.get_outputs()
    output_names = [item.name for item in output_info]
    with np.load(onnx_path.with_suffix(".validation.npz"), allow_pickle=False) as sample:
        case_ids = sorted({key.split(":", 1)[0] for key in sample.files})
        if len(case_ids) < 10:
            raise ValueError("数值验证至少需要十组不同的合法输入样本")
        expected_keys = {
            f"{case}:input:{name}" for case in case_ids for name in input_names
        } | {
            f"{case}:output:{name}" for case in case_ids for name in output_names
        }
        if set(sample.files) != expected_keys:
            raise ValueError(f"验证样本名称与 ONNX 不一致：需要 {sorted(expected_keys)}，实际 {sample.files}")
        cases = []
        loaded_inputs = {}
        for index, case in enumerate(case_ids):
            inputs = {name: sample[f"{case}:input:{name}"] for name in input_names}
            for previous in case_ids[:index]:
                if all(np.array_equal(inputs[name], loaded_inputs[previous][name]) for name in input_names):
                    raise ValueError(f"样本 {case} 与 {previous} 输入完全重复，请提供不同的合法输入")
            loaded_inputs[case] = inputs
            outputs = session.run(output_names, inputs)
            comparisons = []
            for info, actual in zip(output_info, outputs):
                name = info.name
                if not isinstance(actual, np.ndarray):
                    raise ValueError(
                        f"样本 {case} 输出 {name} 为 {type(actual).__name__}，当前验证器只支持张量数组。"
                        "若输出来自 ZipMap，可关闭该包装并保留类别与概率列的对应关系。"
                    )
                expected = sample[f"{case}:output:{name}"]
                if actual.shape != expected.shape:
                    raise ValueError(
                        f"样本 {case} 输出 {name} 形状不一致："
                        f"ONNX {actual.shape}/{actual.dtype}，原框架参考输出 {expected.shape}/{expected.dtype}"
                    )
                if info.type == "tensor(string)":
                    normalized = []
                    for value in (actual, expected):
                        texts = []
                        for element in value.flat:
                            if isinstance(element, str):
                                texts.append(element)
                            elif isinstance(element, bytes):
                                texts.append(element.decode("utf-8"))
                            else:
                                raise ValueError(f"样本 {case} 输出 {name} 的字符串张量包含非字符串元素")
                        normalized.append(np.asarray(texts, dtype=str).reshape(value.shape))
                    np.testing.assert_array_equal(*normalized, err_msg=f"样本 {case} 输出 {name} 字符串内容不一致")
                    comparison = "exact"
                    max_absolute_error = None
                elif actual.dtype != expected.dtype:
                    raise ValueError(f"样本 {case} 输出 {name} 类型不一致：ONNX {actual.dtype}，原框架参考输出 {expected.dtype}")
                elif np.issubdtype(actual.dtype, np.floating):
                    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
                        raise ValueError(f"样本 {case} 输出 {name} 包含非有限值")
                    np.testing.assert_allclose(
                        actual,
                        expected,
                        rtol=RTOL,
                        atol=ATOL,
                        equal_nan=False,
                        err_msg=f"样本 {case} 输出 {name} 数值不一致",
                    )
                    difference = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
                    comparison = "allclose"
                    max_absolute_error = float(difference.max()) if difference.size else 0.0
                elif np.issubdtype(actual.dtype, np.integer) or actual.dtype == np.bool_:
                    np.testing.assert_array_equal(
                        actual,
                        expected,
                        err_msg=f"样本 {case} 输出 {name} 数值不一致",
                    )
                    comparison = "exact"
                    max_absolute_error = None if actual.dtype == np.bool_ else 0
                else:
                    raise ValueError(f"样本 {case} 输出 {name} 的类型 {actual.dtype} 尚不支持比较")
                comparisons.append({
                    "name": name,
                    "shape": list(actual.shape),
                    "dtype": "string" if info.type == "tensor(string)" else str(actual.dtype),
                    "comparison": comparison,
                    "max_absolute_error": max_absolute_error,
                })
            input_records = [
                {
                    "name": name,
                    "shape": list(value.shape),
                    "dtype": str(value.dtype),
                    "nonzero_count": int(np.count_nonzero(value)),
                }
                for name, value in inputs.items()
            ]
            cases.append({"case_id": case, "inputs": input_records, "outputs": comparisons})
    return {
        "onnx_checker": "passed",
        "numerical_comparison": "passed",
        "provider": "CPUExecutionProvider",
        "rtol": RTOL,
        "atol": ATOL,
        "sample_count": len(cases),
        "cases": cases,
        "scope": "仅验证所列样本上的数值一致性；不保证全部输入、分支或动态形状等价，不评估预测准确率和运行性能",
    }


if __name__ == "__main__":
    print(json.dumps(validate_onnx(Path(sys.argv[1])), ensure_ascii=False))
