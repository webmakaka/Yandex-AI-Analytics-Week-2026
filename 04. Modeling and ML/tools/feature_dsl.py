"""Small arithmetic interpreter for reviewing and running model-proposed features."""
import ast
import json
import operator
import numpy as np
import pandas as pd

BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.BitAnd: operator.and_, ast.BitOr: operator.or_}
CMP = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
       ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}
FUNCS = {"log1p": np.log1p, "sqrt": np.sqrt, "abs": np.abs,
         "minimum": np.minimum, "maximum": np.maximum, "clip": np.clip,
         "where": np.where, "sin": np.sin, "cos": np.cos,
         "fillna": lambda x, value: x.fillna(value)}


def feature_plan(text):
    plan = json.loads(text)
    if not isinstance(plan, dict):
        raise ValueError('Expected a JSON object with features.')
    items = plan.get("features")
    if not isinstance(items, list) or not 1 <= len(items) <= 5:
        raise ValueError('Expected between 1 and 5 features.')
    names = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError('Each feature must be a JSON object.')
        name = item.get("name", "")
        expr = item.get("expression", "")
        if not name.isidentifier() or not name.startswith("ai_") or len(name) > 60:
            raise ValueError('A new feature name must start with ai_.')
        if not isinstance(expr, str) or len(expr) > 600:
            raise ValueError('Expression is too long or invalid.')
        for field in ["hypothesis", "availability", "failure_modes"]:
            if not isinstance(item.get(field), str):
                raise ValueError('Missing feature explanation: ' + field)
        names.append(name)
    if len(names) != len(set(names)):
        raise ValueError('Duplicate feature names.')
    return items


def compute_expression(expression, part, allowed):
    tree = ast.parse(expression, mode="eval")
    if len(list(ast.walk(tree))) > 100:
        raise ValueError('Expression is too complex.')

    def run(node):
        if isinstance(node, ast.Expression):
            return run(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float, str):
            if isinstance(node.value, (int, float)) and (not np.isfinite(node.value) or abs(node.value) > 1e6):
                raise ValueError('Invalid constant.')
            return node.value
        if isinstance(node, ast.Name) and node.id in allowed:
            return part[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in BIN:
            return BIN[type(node.op)](run(node.left), run(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = run(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in CMP:
            return CMP[type(node.ops[0])](run(node.left), run(node.comparators[0]))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            args = [run(arg) for arg in node.args]
            if name in FUNCS:
                return FUNCS[name](*args)
            if name in {"group_mean", "group_min", "group_max"} and len(args) == 1:
                values = pd.Series(args[0], index=part.index)
                return values.groupby(part.group_id).transform(name.split("_")[1])
        raise ValueError('Operation or field is outside the feature contract.')

    with np.errstate(all="ignore"):
        result = run(tree)
    result = pd.Series(result, index=part.index, dtype=float)
    if result.isna().any() or not np.isfinite(result.to_numpy()).all():
        raise ValueError('The expression produces NaN/inf. Handle missing values and zero denominators explicitly.')
    return result


def apply_plan(part, baseline_features, plan):
    allowed = set(baseline_features.columns)
    if any(item["name"] in allowed for item in plan):
        raise ValueError('Base features cannot be overwritten.')
    # Same cleaned values are used for training and serving; group ID only for group operators.
    source = baseline_features.copy()
    source["group_id"] = part.group_id
    out = baseline_features.copy()
    for item in plan:
        out[item["name"]] = compute_expression(item["expression"], source, allowed)
    return out
