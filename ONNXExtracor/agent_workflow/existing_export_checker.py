import ast
import json
import os
import tokenize
from pathlib import Path
import argparse


class ExistingExportChecker:
    """静态扫描 Python 源码，记录真实存在的 torch.onnx 导出调用。"""

    def __init__(self, repo_path: str, output_path: str):# repo_path:仓库路径 outputpath：json文件路径
        self.repo_path = Path(repo_path).resolve()
        self.output_path = Path(output_path).resolve()
        self.exclude_dirs = {
            '.git', '__pycache__', '.venv', 'venv', 'myenv', 'site-packages'
        }
        self.export_scripts = []
        self.scan_errors = []

    def _read_python_file(self, file_path: Path):
        """按照 Python 源文件声明的编码读取文件，不执行文件中的代码。"""
        try:
            with tokenize.open(file_path) as f:
                return f.read(), None
        except (OSError, UnicodeError, SyntaxError, LookupError) as error:
            return None, str(error)

    def _collect_import_aliases(self, tree: ast.AST):
        """收集能够明确追溯到 torch、torch.onnx 和 export 的本地名称。"""
        aliases = {
            'torch_modules': set(),
            'onnx_modules': set(),
            'export_functions': set(),
        }

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == 'torch':
                        local_name = alias.asname or 'torch'
                        aliases['torch_modules'].add(local_name)
                    elif alias.name == 'torch.onnx':
                        if alias.asname:
                            aliases['onnx_modules'].add(alias.asname)
                        else:
                            aliases['torch_modules'].add('torch')

            elif isinstance(node, ast.ImportFrom):
                if node.module == 'torch.onnx':
                    for alias in node.names:
                        if alias.name in {'export', 'dynamo_export'}:
                            local_name = alias.asname or alias.name
                            aliases['export_functions'].add(local_name)
                elif node.module == 'torch':
                    for alias in node.names:
                        if alias.name == 'onnx':
                            local_name = alias.asname or alias.name
                            aliases['onnx_modules'].add(local_name)

        return aliases

    def _get_call_name(self, func: ast.AST):
        """把调用目标转换成 export 或 torch.onnx.export 形式的名称。"""
        if isinstance(func, ast.Name):
            return func.id

        if isinstance(func, ast.Attribute):
            parent_name = self._get_call_name(func.value)
            if parent_name:
                return f'{parent_name}.{func.attr}'

        return None

    def _is_onnx_export_call(self, func: ast.AST, aliases):
        """根据导入来源判断调用是否属于 PyTorch ONNX 导出接口。"""
        call_name = self._get_call_name(func)
        if not call_name:
            return False

        if call_name in aliases['export_functions']:
            return True

        for module_name in aliases['onnx_modules']:
            if call_name in {
                f'{module_name}.export',
                f'{module_name}.dynamo_export',
            }:
                return True

        for module_name in aliases['torch_modules']:
            if call_name in {
                f'{module_name}.onnx.export',
                f'{module_name}.onnx.dynamo_export',
            }:
                return True

        return False

    def _get_source_text(self, source: str, node: ast.AST):
        """取得语法节点对应的原始代码"""
        text = ast.get_source_segment(source, node)
        return text.strip() if text is not None else type(node).__name__

    def _build_parent_map(self, tree: ast.AST):
        parent_map = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                parent_map[child] = parent
        return parent_map

    def _build_export_context(self, tree, call_node, source, parent_map):
        scope_node = None
        current = parent_map.get(call_node)
        while current is not None:
            if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)):
                scope_node = current
                break
            current = parent_map.get(current)

        if scope_node is None:
            scope_info = {
                'type': 'module',
                'name': '<module>',
                'qualified_name': '<module>',
                'line': 1,
            }
            scope_arguments = set()
            search_root = tree
        else:
            class_names = []
            current = parent_map.get(scope_node)
            while current is not None:
                if isinstance(current, ast.ClassDef):
                    class_names.append(current.name)
                current = parent_map.get(current)
            class_names.reverse()

            scope_info = {
                'type': 'method' if class_names else 'function',
                'name': scope_node.name,
                'qualified_name': '.'.join(class_names + [scope_node.name]),
                'line': scope_node.lineno,
            }
            arguments = scope_node.args
            scope_arguments = set()
            for argument in arguments.posonlyargs + arguments.args:
                scope_arguments.add(argument.arg)
            for argument in arguments.kwonlyargs:
                scope_arguments.add(argument.arg)
            if arguments.vararg is not None:
                scope_arguments.add(arguments.vararg.arg)
            if arguments.kwarg is not None:
                scope_arguments.add(arguments.kwarg.arg)
            search_root = scope_node

        def belongs_to_scope(node):
            current_node = parent_map.get(node)
            while current_node is not None:
                if isinstance(current_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    return current_node is scope_node
                if isinstance(current_node, ast.ClassDef):
                    return False
                current_node = parent_map.get(current_node)
            return scope_node is None

        assignments = {}
        for node in ast.walk(search_root):
            if not hasattr(node, 'lineno') or node.lineno >= call_node.lineno:
                continue
            if not belongs_to_scope(node):
                continue

            if isinstance(node, ast.Assign):
                targets = node.targets
                value = node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                targets = [node.target]
                value = node.value
            elif isinstance(node, ast.NamedExpr):
                targets = [node.target]
                value = node.value
            else:
                continue

            for target in targets:
                stored_names = []
                for part in ast.walk(target):
                    if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Store):
                        stored_names.append(part.id)
                for name in stored_names:
                    assignments.setdefault(name, []).append({
                        'line': node.lineno,
                        'statement': self._get_source_text(source, node),
                        'value_expression': self._get_source_text(source, value),
                        'value_node': value,
                    })

        for records in assignments.values():
            records.sort(key=lambda item: item['line'])

        def trace_expression(node, seen=None):
            if seen is None:
                seen = set()

            loaded_names = []
            for part in ast.walk(node):
                if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Load):
                    if part.id not in loaded_names:
                        loaded_names.append(part.id)

            traces = []
            for name in loaded_names:
                if name in seen:
                    continue
                next_seen = set(seen)
                next_seen.add(name)
                records = assignments.get(name, [])

                if records:
                    record = records[-1]
                    traces.append({
                        'name': name,
                        'source_type': 'assignment',
                        'line': record['line'],
                        'statement': record['statement'],
                        'value_expression': record['value_expression'],
                        'dependencies': trace_expression(record['value_node'], next_seen),
                    })
                elif name in scope_arguments:
                    traces.append({
                        'name': name,
                        'source_type': 'parameter',
                    })
                else:
                    traces.append({
                        'name': name,
                        'source_type': 'unresolved',
                    })
            return traces

        def build_argument_info(node):
            return {
                'expression': self._get_source_text(source, node),
                'sources': trace_expression(node),
            }

        positional = []
        for argument in call_node.args:
            positional.append(build_argument_info(argument))

        keywords = {}
        for keyword in call_node.keywords:
            keyword_name = keyword.arg if keyword.arg is not None else '**'
            keywords[keyword_name] = build_argument_info(keyword.value)

        model_argument = keywords.get('model') or (positional[0] if positional else None)
        input_argument = keywords.get('args') or (positional[1] if len(positional) > 1 else None)
        call_name = self._get_call_name(call_node.func) or ''
        if call_name.endswith('dynamo_export'):
            output_argument = None
        else:
            output_argument = keywords.get('f') or (positional[2] if len(positional) > 2 else None)

        def is_main_guard(node):
            if not isinstance(node, ast.If):
                return False
            if not isinstance(node.test, ast.Compare):
                return False
            test = node.test
            if len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq):
                return False
            if len(test.comparators) != 1:
                return False

            pairs = (
                (test.left, test.comparators[0]),
                (test.comparators[0], test.left),
            )
            for first, second in pairs:
                if isinstance(first, ast.Name) and first.id == '__name__' and isinstance(second, ast.Constant) and second.value == '__main__':
                    return True
            return False

        def is_inside_main_guard(node):
            current_node = parent_map.get(node)
            while current_node is not None:
                if is_main_guard(current_node):
                    return True
                current_node = parent_map.get(current_node)
            return False

        control_flow = []
        child = call_node
        current = parent_map.get(call_node)
        while current is not None:
            control_item = None
            if isinstance(current, ast.If):
                control_item = {
                    'type': 'if',
                    'line': current.lineno,
                    'condition': self._get_source_text(source, current.test),
                    'branch': 'body' if child in current.body else 'else',
                    'is_main_guard': is_main_guard(current),
                }
            elif isinstance(current, ast.While):
                control_item = {
                    'type': 'while',
                    'line': current.lineno,
                    'condition': self._get_source_text(source, current.test),
                }
            elif isinstance(current, (ast.For, ast.AsyncFor)):
                control_item = {
                    'type': 'async_for' if isinstance(current, ast.AsyncFor) else 'for',
                    'line': current.lineno,
                    'target': self._get_source_text(source, current.target),
                    'iterator': self._get_source_text(source, current.iter),
                }
            elif isinstance(current, ast.Try):
                control_item = {
                    'type': 'try',
                    'line': current.lineno,
                }
            elif isinstance(current, (ast.With, ast.AsyncWith)):
                control_item = {
                    'type': 'async_with' if isinstance(current, ast.AsyncWith) else 'with',
                    'line': current.lineno,
                }

            if control_item is not None:
                control_flow.append(control_item)
            child = current
            current = parent_map.get(current)
        control_flow.reverse()

        if scope_node is None:
            entry_calls = [{
                'type': 'module_execution',
                'line': 1,
                'expression': '<module>',
                'inside_main_guard': False,
            }]
        else:
            entry_calls = []
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                if isinstance(node.func, ast.Name):
                    called_name = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    called_name = node.func.attr
                else:
                    called_name = None
                if called_name != scope_node.name:
                    continue

                enclosing_scope = None
                current_node = parent_map.get(node)
                while current_node is not None:
                    if isinstance(current_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        enclosing_scope = current_node
                        break
                    current_node = parent_map.get(current_node)
                if enclosing_scope is scope_node:
                    continue

                entry_calls.append({
                    'type': 'function_call',
                    'line': node.lineno,
                    'expression': self._get_source_text(source, node),
                    'inside_main_guard': is_inside_main_guard(node),
                })
            entry_calls.sort(key=lambda item: item['line'])

        return {
            'call_expression': self._get_source_text(source, call_node),
            'scope': scope_info,
            'control_flow': control_flow,
            'arguments': {
                'positional': positional,
                'keywords': keywords,
                'model': model_argument,
                'input': input_argument,
                'output': output_argument,
            },
            'entry_calls': entry_calls,
        }

    def _scan_python_file(self, file_path: Path):
        """扫描单个 Python 文件，并记录其中的 ONNX 导出调用。"""
        source, error = self._read_python_file(file_path)
        if error is not None:
            self.scan_errors.append({
                'file_path': str(file_path),
                'error': error,
            })
            return

        try:
            tree = ast.parse(source, filename=str(file_path))
        except SyntaxError as error:
            self.scan_errors.append({
                'file_path': str(file_path),
                'error': str(error),
            })
            return

        aliases = self._collect_import_aliases(tree)
        parent_map = self._build_parent_map(tree)
        export_calls = []

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if not self._is_onnx_export_call(node.func, aliases):
                continue

            export_calls.append({
                'line': node.lineno,
                'column': node.col_offset,
                'call_name': self._get_call_name(node.func),
            })
            context = self._build_export_context(tree, node, source, parent_map)
            export_calls[-1]['context'] = context

        if export_calls:
            self.export_scripts.append({
                'file_path': str(file_path),
                'export_calls': sorted(export_calls, key=lambda item: (item['line'], item['column'])),
            })

    def _record_walk_error(self, error):
        """记录目录遍历错误，避免把扫描失败解释为没有导出脚本。"""
        error_path = Path(error.filename or self.repo_path).resolve()
        self.scan_errors.append({
            'file_path': str(error_path),
            'error': str(error),
        })

    def inspect_file(self, file_path: str):
        """检查项目内指定的 Python 文件，并返回本次检查结果。"""

        if not self.repo_path.is_dir():
            raise ValueError("项目路径不存在或不是目录")

        file_path = Path(file_path)

        if not file_path.is_absolute():
            file_path = self.repo_path / file_path

        file_path = file_path.resolve()

        if not file_path.is_relative_to(self.repo_path):
            raise ValueError("待检查文件必须位于当前项目内")

        if file_path.suffix != ".py":
            raise ValueError("待检查文件必须是 Python 文件")

        self.export_scripts.clear()
        self.scan_errors.clear()

        self._scan_python_file(file_path)

        relative_path = file_path.relative_to(self.repo_path).as_posix()

        for export_script in self.export_scripts:
            for export_call in export_script["export_calls"]:
                line = export_call["line"]
                column = export_call["column"]
                export_call["candidate_id"] = f"export_call:{relative_path}:{line}:{column}"

        result = self._build_result()

        result["export_scripts"] = self.export_scripts.copy()
        result["scan_errors"] = self.scan_errors.copy()

        result["scan_scope"] = "single_file"
        result["file_path"] = relative_path

        return result

    def scan(self):
        """扫描整个仓库，并返回可写入 JSON 的检测结果。"""
        self.export_scripts.clear()
        self.scan_errors.clear()

        if not self.repo_path.is_dir():
            self.scan_errors.append({
                'file_path': str(self.repo_path),
                'error': '原项目目录不存在或不是目录',
            })
            return self._build_result()

        for dirpath, dirnames, filenames in os.walk(self.repo_path, onerror=self._record_walk_error):
            included_dirnames = []
            for name in dirnames:
                if name not in self.exclude_dirs and not (Path(dirpath) / name / 'pyvenv.cfg').is_file():
                    included_dirnames.append(name)
            dirnames[:] = sorted(included_dirnames)

            for filename in sorted(filenames):
                if not filename.endswith('.py'):
                    continue
                file_path = (Path(dirpath) / filename).resolve()
                self._scan_python_file(file_path)

        self.export_scripts.sort(key=lambda item: item['file_path'])
        self.scan_errors.sort(key=lambda item: item['file_path'])
        return self._build_result()

    def _build_result(self):
        """集中构造检测报告，确保成功和失败路径使用相同格式。"""
        return {
            'repo_path': str(self.repo_path),
            'has_export_script': bool(self.export_scripts),
            'export_script_count': len(self.export_scripts),
            'export_scripts': self.export_scripts,
            'scan_complete': not self.scan_errors,
            'scan_errors': self.scan_errors,
        }

    def save_result(self):
        """执行扫描并把检测结果写入 JSON 文件。"""
        result = self.scan()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        return result


def main():
    parser = argparse.ArgumentParser(description="查找项目或指定文件中的 ONNX 导出候选")
    parser.add_argument("repo_path", help="待分析项目的根目录")
    parser.add_argument("output_path", nargs="?", default="existing_export_scripts.json")
    parser.add_argument("--file", help="只检查项目内指定的 Python 文件")
    args = parser.parse_args()
    repo_path = args.repo_path
    output_path = args.output_path

    checker = ExistingExportChecker(repo_path, output_path)
    if args.file is not None:
        try:
            result = checker.inspect_file(args.file)
        except ValueError as error:
            parser.error(str(error))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    result = checker.save_result()
    print(f"发现 {result['export_script_count']} 个包含 PyTorch ONNX 导出调用的 Python 文件")

    if not result['scan_complete']:
        print(f"有 {len(result['scan_errors'])} 个路径或文件未能完成扫描")


if __name__ == '__main__':
    main()
