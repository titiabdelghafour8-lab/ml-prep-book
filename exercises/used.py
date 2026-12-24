"""For the tests: which functions and classes of other libraries does a file really use?"""
import ast


def names_used(source: str) -> set[str]:
    """Full names, such as torch.nn.functional.linear for `F.linear`. Methods of other objects come with a dot in front: `.roll`.

    Comments, texts, unused imports and names that the file defines itself do not count.
    """
    tree, known, used = ast.parse(source), {}, set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            known |= {a.asname or a.name.split(".")[0]: a.name if a.asname else a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            known |= {a.asname or a.name: f"{node.module}.{a.name}" for a in node.names}
            used |= {f"{node.module}.*" for a in node.names if a.name == "*"}

    def full(node: ast.AST) -> str | None:
        if isinstance(node, ast.Name):
            return known.get(node.id)
        base = full(node.value) if isinstance(node, ast.Attribute) else None
        return f"{base}.{node.attr}" if base else None

    for node in tree.body:  # `layers = nn` at the top of the file is another name for the same thing
        if isinstance(node, ast.Assign) and full(node.value):
            known |= {t.id: full(node.value) for t in node.targets if isinstance(t, ast.Name)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            used.add(full(node) or f".{node.attr}")
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in known:
            used.add(known[node.id])
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) > 1:
            if isinstance(node.args[1], ast.Constant):
                used.add(f"{full(node.args[0]) or ''}.{node.args[1].value}")
    return used
