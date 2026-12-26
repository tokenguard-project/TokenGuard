"""Static proof of literal Python file-range printing; never execute scripts."""

import ast
import re

from src.engine import settings


_FORM = ast.dump(ast.parse("""from pathlib import Path
for file, start, end in []:
    print(f'--- {file}:{start}-{end} ---')
    lines = Path(file).read_text().splitlines()
    for index in range(start, end + 1):
        print(f'{index}: {lines[index - 1]}')
"""))


_FORM2 = ast.dump(ast.parse("""file = ''
start = 0
end = 0
lines = Path(file).read_text().splitlines()
for index in range(start, end + 1):
    print(f'{index}: {lines[index - 1]}')
"""))


class _Names(ast.NodeTransformer):
    def __init__(self, names):
        self.names = names

    def visit_Name(self, node):
        return ast.Name(id=self.names.get(node.id, node.id), ctx=node.ctx)


def python_read_output(command, content):
    """Bind every printed line to its literal file and range, with no gaps."""
    ranges = python_read_ranges(command)
    if ranges is None or not isinstance(content, str):
        return None
    window_rows = python_read_window(command)
    if window_rows is not None and len(window_rows) == 1:
        # The literal-bind form prints ``index: text`` directly, no header.
        path, start, end = window_rows[0]
        result = {}
        window = iter(content.splitlines())
        for number in range(start, end + 1):
            line = next(window, None)
            prefix = f'{number}: '
            if line is None or not line.startswith(prefix):
                break
            result[(path, number)] = line[len(prefix):]
        else:
            if next(window, None) is None:
                return result
    lines = iter(content.splitlines())
    result = {}
    for path, start, end in ranges:
        if next(lines, None) != f'--- {path}:{start}-{end} ---':
            return None
        for number in range(start, end + 1):
            line = next(lines, None)
            prefix = f'{number}: '
            if line is None or not line.startswith(prefix):
                return None
            value = line[len(prefix):]
            key = (path, number)
            if key in result and result[key] != value:
                return None
            result[key] = value
    return result if next(lines, None) is None else None


def python_read_ranges(command):
    """Prove a literal list of (file, first, last) printed by a bounded loop.

    Compare the entire AST, including output indexing and all statements.
    A quoted heredoc prevents shell expansion; no Python is evaluated except
    literal tuples. Repeated file names remain separate intervals.
    """
    tree = _heredoc_tree(command)
    if tree is None:
        return None
    try:
        canonical = _canonical_ranges(tree)
        if canonical is not None:
            return canonical
        if settings.enabled("RQ1_A1_PY_READ"):
            return _literal_window_ranges(tree)
        return None
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return None


def python_read_window(command):
    """The (file, first, last) rows of the literal-bind window form only."""
    if not settings.enabled("RQ1_A1_PY_READ"):
        return None
    tree = _heredoc_tree(command)
    if tree is None:
        return None
    try:
        return _literal_window_ranges(tree)
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return None


def _heredoc_tree(command):
    """The parsed body of a quoted ``python3 - <<'X'`` heredoc, else ``None``."""
    if not isinstance(command, str):
        return None
    lines = command.strip().splitlines()
    if len(lines) < 3:
        return None
    header = re.fullmatch(r"python3?\s+-\s+<<(['\"])([A-Za-z_]\w*)\1", lines[0])
    if header is None or lines[-1] != header[2] or header[2] in lines[1:-1]:
        return None
    try:
        return ast.parse('\n'.join(lines[1:-1]))
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return None


def _canonical_ranges(tree):
    if len(tree.body) != 2 or not isinstance(tree.body[1], ast.For):
        return None
    loop = tree.body[1]
    if (not isinstance(loop.target, ast.Tuple) or len(loop.target.elts) != 3
            or not all(isinstance(n, ast.Name) for n in loop.target.elts)
            or len(loop.body) != 3 or not isinstance(loop.body[1], ast.Assign)
            or not isinstance(loop.body[1].targets[0], ast.Name)
            or not isinstance(loop.body[2], ast.For)
            or not isinstance(loop.body[2].target, ast.Name)):
        return None
    names = [n.id for n in loop.target.elts] + [loop.body[1].targets[0].id, loop.body[2].target.id]
    if len(set(names)) != 5 or set(names) & {'Path', 'print', 'range'}:
        return None
    ranges = ast.literal_eval(loop.iter)
    if not isinstance(ranges, (list, tuple)) or not ranges:
        return None
    if not _ranges_ok(ranges):
        return None
    loop.iter = ast.List(elts=[], ctx=ast.Load())
    tree = _Names(dict(zip(names, ['file', 'start', 'end', 'lines', 'index']))).visit(tree)
    return tuple(ranges) if ast.dump(tree) == _FORM else None


def _ranges_ok(ranges):
    return all(
        isinstance(row, tuple) and len(row) == 3
        and isinstance(row[0], str) and row[0]
        and not re.search(r'[\x00\r\n*?\[\]]', row[0])
        and not row[0].startswith(('/dev/', '/proc/', '/sys/'))
        and type(row[1]) is int and type(row[2]) is int
        and 1 <= row[1] <= row[2]
        for row in ranges)


def _literal_window_ranges(tree):
    """A bounded printer built on literal binds, up to a renaming of the names.

    ``f = 'path'; a = M; b = N`` then ``lines = Path(f).read_text().splitlines()``
    then ``for i in range(a, b + 1): print(f'{i}: {lines[i - 1]}')``.  Only
    ``pathlib`` imports may lead; nothing is evaluated beyond the literal binds.
    """
    body = list(tree.body)
    while body and isinstance(body[0], (ast.Import, ast.ImportFrom)):
        node = body.pop(0)
        module = getattr(node, "module", None)
        if not (module == "pathlib"
                or all(alias.name == "pathlib" for alias in node.names)):
            return None
    if len(body) != 5:
        return None
    binds = {}
    for stmt in body[:3]:
        if (not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1
                or not isinstance(stmt.targets[0], ast.Name)
                or not isinstance(stmt.value, ast.Constant)
                or type(stmt.value.value) not in {str, int}):
            return None
        binds[stmt.targets[0].id] = stmt.value.value
    read = body[3]
    if (not isinstance(read, ast.Assign) or len(read.targets) != 1
            or not isinstance(read.targets[0], ast.Name)):
        return None
    loop = body[4]
    if (not isinstance(loop, ast.For) or not isinstance(loop.target, ast.Name)
            or not isinstance(loop.iter, ast.Call) or len(loop.iter.args) != 2
            or not isinstance(loop.iter.func, ast.Name) or loop.iter.func.id != "range"
            or not isinstance(loop.iter.args[0], ast.Name)
            or not isinstance(loop.iter.args[1], ast.BinOp)
            or not isinstance(loop.iter.args[1].op, ast.Add)
            or not isinstance(loop.iter.args[1].left, ast.Name)
            or not isinstance(loop.iter.args[1].right, ast.Constant)
            or loop.iter.args[1].right.value != 1):
        return None
    file_name = _path_call_arg(read.value)
    start_name, end_name = loop.iter.args[0].id, loop.iter.args[1].left.id
    rows = ((binds.get(file_name), binds.get(start_name), binds.get(end_name)),)
    if file_name is None or file_name == read.targets[0].id or not _ranges_ok(rows):
        return None
    names = {file_name: 'file', start_name: 'start', end_name: 'end',
             read.targets[0].id: 'lines', loop.target.id: 'index'}
    if len(names) != 5 or set(names) & {'Path', 'print', 'range'}:
        return None
    renamed = ast.Module(body=body, type_ignores=[])
    for stmt in renamed.body[:3]:
        stmt.value = ast.Constant(value='' if type(stmt.value.value) is str else 0)
    tree = _Names(names).visit(renamed)
    return rows if ast.dump(tree) == _FORM2 else None


def _path_call_arg(value):
    """The bound name inside ``Path(<name>)`` anywhere in an expression."""
    func = value.func if isinstance(value, ast.Call) else None
    if ((isinstance(func, ast.Name) and func.id == "Path")
            or (isinstance(func, ast.Attribute) and func.attr == "Path")):
        return value.args[0].id if len(value.args) == 1 and isinstance(value.args[0], ast.Name) else None
    for node in ast.walk(value):
        if isinstance(node, ast.Call) and node is not value:
            found = _path_call_arg(node)
            if found is not None:
                return found
    return None
