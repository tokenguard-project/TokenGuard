"""Prove a fully-shown Python extraction script is read-only.

The whitelist answers one narrow question: does this complete source only
read files, parse data and print? Anything unknown — an unlisted module, a
method outside the table, a non-local write — fails the proof. The source
must already be in the record; this module never opens the named file.
"""

from __future__ import annotations

import ast

_BUILTINS = {
    'print', 'open', 'len', 'isinstance', 'str', 'int', 'float', 'bool', 'dict',
    'list', 'set', 'tuple', 'enumerate', 'range', 'sorted', 'min', 'max', 'sum',
    'next', 'zip', 'repr', 'Exception', 'ValueError', 'abs', 'all', 'any',
    'bin', 'bytes', 'bytearray', 'callable', 'chr', 'complex', 'divmod',
    'filter', 'format', 'frozenset', 'getattr', 'hasattr', 'hash', 'hex',
    'input', 'iter', 'map', 'oct', 'ord', 'pow', 'reversed', 'round', 'slice',
    'super', 'type', 'vars', 'dir', 'id',
    'IndexError', 'KeyError', 'TypeError', 'AttributeError', 'StopIteration',
    'NotImplementedError', 'RuntimeError', 'OSError', 'IOError', 'FileNotFoundError',
}
# Method names that only read or transform the receiver. Anything that can
# mutate the filesystem (write, mkdir, rename …) stays out; ``replace`` is
# additionally refused when a pathlib/os import is present, since
# ``Path.replace`` renames while ``str.replace`` does not.
_METHODS = {
    'read', 'readline', 'readlines', 'get', 'items', 'keys', 'values', 'strip',
    'lstrip', 'rstrip', 'split', 'splitlines', 'join', 'replace', 'startswith',
    'endswith', 'lower', 'upper', 'append', 'extend', 'format',
    'rsplit', 'partition', 'rpartition', 'title', 'capitalize', 'casefold',
    'swapcase', 'center', 'ljust', 'rjust', 'zfill', 'expandtabs', 'encode',
    'decode', 'find', 'rfind', 'index', 'rindex', 'count', 'isdigit', 'isalpha',
    'isalnum', 'isspace', 'isnumeric', 'isdecimal', 'isidentifier', 'islower',
    'isupper', 'istitle', 'removeprefix', 'removesuffix', 'translate',
    'close', 'seek', 'tell', 'fileno', 'peek',
    'copy', 'update', 'setdefault', 'pop', 'popitem', 'clear', 'add',
    'discard', 'difference', 'union', 'intersection', 'issubset', 'issuperset',
    'symmetric_difference', 'insert', 'remove', 'reverse', 'sort',
    'hexdigest', 'digest', 'groups', 'groupdict', 'start', 'end', 'span',
    'expand', 'sub', 'subn', 'fullmatch', 'search', 'match', 'findall',
    'finditer', 'read_text', 'read_bytes', 'exists', 'is_file', 'is_dir',
    'is_symlink', 'is_absolute', 'is_relative_to', 'stat', 'lstat', 'iterdir',
    'glob', 'rglob', 'resolve', 'absolute', 'joinpath', 'with_name',
    'with_stem', 'with_suffix', 'with_segments', 'relative_to', 'as_posix',
    'match', 'full_match', 'samefile', 'owner', 'group', 'readlink', 'cwd',
    'home', 'anchor', 'parents', 'parse_args', 'add_argument', 'add_subparsers',
}
# Attribute calls that are allowed as ``module.func(...)`` or deeper paths.
_MODULE_CALLS = {
    'json.loads', 'json.load', 'json.dumps', 're.search', 're.match',
    're.findall', 're.sub', 're.fullmatch', 're.finditer', 're.compile',
    're.escape', 're.split', 're.subn',
    'os.getcwd', 'os.listdir', 'os.scandir', 'os.stat', 'os.lstat', 'os.walk',
    'os.getpid', 'os.getlogin', 'os.cpu_count', 'os.uname',
    'os.get_terminal_size', 'os.readlink', 'os.ismount', 'os.getuid',
    'os.geteuid', 'os.getgid', 'os.getegid', 'os.getenv', 'os.path.exists',
    'os.path.isfile', 'os.path.isdir', 'os.path.islink', 'os.path.getsize',
    'os.path.getmtime', 'os.path.getatime', 'os.path.getctime', 'os.path.join',
    'os.path.basename', 'os.path.dirname', 'os.path.abspath', 'os.path.normpath',
    'os.path.realpath', 'os.path.relpath', 'os.path.splitext', 'os.path.split',
    'os.path.expanduser', 'os.path.expandvars', 'os.path.commonpath',
    'os.path.samefile', 'os.path.lexists', 'os.path.ismount',
    'glob.glob', 'glob.iglob', 'glob.escape',
    'pathlib.Path', 'pathlib.PurePath', 'pathlib.PurePosixPath',
    'pathlib.PureWindowsPath', 'pathlib.Path.cwd', 'pathlib.Path.home',
    'hashlib.md5', 'hashlib.sha1', 'hashlib.sha224', 'hashlib.sha256',
    'hashlib.sha384', 'hashlib.sha512', 'hashlib.sha3_224', 'hashlib.sha3_256',
    'hashlib.sha3_384', 'hashlib.sha3_512', 'hashlib.blake2b', 'hashlib.blake2s',
    'hashlib.new', 'hashlib.file_digest',
    'base64.b64encode', 'base64.b64decode', 'base64.b32encode',
    'base64.b32decode', 'base64.b16encode', 'base64.b16decode',
    'base64.a85encode', 'base64.a85decode', 'base64.urlsafe_b64encode',
    'base64.urlsafe_b64decode', 'base64.standard_b64encode',
    'base64.standard_b64decode',
    'io.StringIO', 'io.BytesIO', 'io.TextIOWrapper',
    'pprint.pprint', 'pprint.pformat', 'pprint.isreadable',
    'collections.Counter', 'collections.defaultdict', 'collections.OrderedDict',
    'collections.deque', 'collections.namedtuple', 'collections.ChainMap',
    'csv.reader', 'csv.DictReader', 'csv.Sniffer', 'csv.get_dialect',
    'argparse.ArgumentParser', 'dataclasses.dataclass', 'dataclasses.field',
    'dataclasses.asdict', 'dataclasses.astuple', 'enum.Enum', 'enum.IntEnum',
    'enum.Flag', 'enum.IntFlag', 'enum.StrEnum',
    'sys.version_info', 'sys.getsizeof', 'sys.getdefaultencoding',
    'sys.getfilesystemencoding', 'sys.getrecursionlimit', 'sys.intern',
    'stat.filemode', 'shlex.split', 'shlex.quote', 'shlex.join',
    'binascii.hexlify', 'binascii.unhexlify', 'binascii.a2b_hex',
    'binascii.b2a_hex', 'zlib.compress', 'zlib.decompress', 'zlib.crc32',
    'zlib.adler32', 'struct.pack', 'struct.unpack', 'struct.unpack_from',
    'struct.calcsize', 'textwrap.fill', 'textwrap.wrap', 'textwrap.shorten',
    'textwrap.indent', 'textwrap.dedent', 'unicodedata.normalize',
    'unicodedata.category', 'unicodedata.name', 'unicodedata.lookup',
    'decimal.Decimal', 'fractions.Fraction', 'copy.copy', 'copy.deepcopy',
}
# Modules whose functions never touch the filesystem: any ``mod.func(...)``
# call is allowed for these. Modules that can open files for writing
# (subprocess, shutil, tempfile, codecs, logging …) stay out entirely.
_PURE_FUNC_MODULES = {
    'itertools', 'functools', 'math', 'operator', 'string', 'typing',
    'unicodedata', 'difflib',
}
# Modules whose calls must appear in _MODULE_CALLS or _METHODS.
_READ_MODULES = {'json', 'sys', 're', 'os', 'pathlib', 'glob', 'hashlib',
                 'base64', 'io', 'pprint', 'collections', 'csv', 'argparse',
                 'dataclasses', 'enum', 'stat', 'shlex', 'binascii', 'zlib',
                 'struct', 'textwrap', 'decimal', 'fractions', 'copy',
                 'os.path'}
# Attributes that are safe on strings but dangerous on filesystem objects.
_FS_ATTR_DANGER = {'replace', 'open', 'write', 'writelines', 'write_text',
                   'write_bytes', 'mkdir', 'rmdir', 'unlink', 'rename', 'touch',
                   'chmod', 'chown', 'symlink_to', 'hardlink_to', 'makedirs',
                   'removedirs', 'rename', 'system', 'popen', 'remove',
                   'setenv', 'putenv', 'unsetenv', 'chdir', 'execv', 'execve',
                   'kill', 'link', 'mkfifo', 'mknod', 'replace', 'sendfile',
                   'spawnl', 'spawnv', 'startfile', 'truncate', 'utime'}


def _import_roots(tree: ast.AST) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".", 1)[0])
    return roots


def python_script_readonly(source: str | None) -> bool:
    """Whether *source* parses and only performs read/parse/print work."""
    if not isinstance(source, str) or not source.strip():
        return False
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return False
    if _import_roots(tree) & {'os', 'pathlib', 'shutil'}:
        # Path.replace/rename and os.* write forms become reachable.
        method_table = _METHODS - _FS_ATTR_DANGER
    else:
        method_table = _METHODS
    functions = {
        node.name for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    imported_names = {
        alias.asname or alias.name
        for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root not in _READ_MODULES and root not in _PURE_FUNC_MODULES:
                    return False
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".", 1)[0]
            if root not in _READ_MODULES and root not in _PURE_FUNC_MODULES:
                return False
            for alias in node.names:
                if alias.name == "*" or root in {"os", "pathlib", "shutil"} \
                        and alias.name in _FS_ATTR_DANGER:
                    return False
        elif isinstance(node, (ast.Delete, ast.Global, ast.Nonlocal)):
            return False
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if not isinstance(target, (ast.Attribute, ast.Subscript)):
                    continue
                root = target.value
                while isinstance(root, (ast.Attribute, ast.Subscript)):
                    root = root.value
                if isinstance(root, ast.Name) and (
                        root.id in _import_roots(tree) or root.id in imported_names):
                    # os.environ[...] = v / sys.attr = v mutations are out.
                    return False
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                if func.id not in _BUILTINS | functions | imported_names:
                    return False
                if func.id == 'open':
                    mode = node.args[1] if len(node.args) > 1 else next(
                        (keyword.value for keyword in node.keywords
                         if keyword.arg == 'mode'),
                        ast.Constant('r'))
                    if (not isinstance(mode, ast.Constant)
                            or mode.value not in {'r', 'rt', 'rb'}):
                        return False
            elif isinstance(func, ast.Attribute):
                try:
                    full = ast.unparse(func)
                except (ValueError, RecursionError):
                    return False
                if full in _MODULE_CALLS:
                    continue
                root = full.split(".", 1)[0]
                if root in _PURE_FUNC_MODULES:
                    continue
                if func.attr not in method_table:
                    return False
            else:
                return False
    return True
