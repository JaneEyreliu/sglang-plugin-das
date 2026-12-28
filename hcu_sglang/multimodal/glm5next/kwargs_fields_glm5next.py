# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import ast
from inspect import Parameter, getsource, isfunction, signature, unwrap
from textwrap import dedent
from typing import NamedTuple


_KEYWORD = (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
_POSITIONAL = (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
_MAX_FORWARDING_DEPTH = 6


def _keyword_parameters(function):
    return {
        name
        for name, param in signature(function).parameters.items()
        if param.kind in _KEYWORD
    }


class _Mapping(NamedTuple):
    forwarded: bool = False
    keys: frozenset = frozenset()
    blocked: frozenset = frozenset()

    def edit(self, keys, *, remove=False):
        keys = frozenset(keys)
        updated = self.keys - keys if remove else self.keys | keys
        return _Mapping(self.forwarded, updated, self.blocked | keys)

    def overlay(self, right):
        if right.forwarded:
            blocked = (
                (self.blocked & right.blocked) if self.forwarded else right.blocked
            )
            blocked |= right.keys
        else:
            blocked = self.blocked | right.keys
        return _Mapping(
            self.forwarded or right.forwarded, self.keys | right.keys, blocked
        )


class _Method(NamedTuple):
    function: object
    cls: type = None
    owner: type = None
    bound: bool = False


def _method(cls, name, *, after=None):
    owners = cls.__mro__
    if after is not None:
        if after not in owners:
            return None
        owners = owners[owners.index(after) + 1 :]
    for owner in owners:
        if name not in vars(owner):
            continue
        member = vars(owner)[name]
        bound = not isinstance(member, staticmethod)
        function = (
            member.__func__ if not bound or isinstance(member, classmethod) else member
        )
        return (
            _Method(unwrap(function), cls, owner, bound)
            if isfunction(function)
            else None
        )
    return None


def _key(node):
    return (
        node.value
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
        else None
    )


def _compares(node, operators):
    return (
        isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and isinstance(node.ops[0], operators)
    )


def _raises_assertion(statements):
    if len(statements) != 1 or not isinstance(statements[0], ast.Raise):
        return False
    error = statements[0].exc
    error = error.func if isinstance(error, ast.Call) else error
    return isinstance(error, ast.Name) and error.id == "AssertionError"


class _Fields:
    def __init__(self, config=False, metadata=()):
        self.config = config
        self.metadata = _Mapping(keys=frozenset(metadata))
        self.names = set()
        self.attributes = {}
        self.active = set()

    def read(self, mapping, *keys):
        if mapping.forwarded:
            self.names.update(set(keys) - mapping.blocked - {None})

    def scan(self, method, forwarded, args=(), keywords=None):
        if (
            method is None
            or method in self.active
            or len(self.active) >= _MAX_FORWARDING_DEPTH
        ):
            return
        self.active.add(method)
        self.scan_method(method, forwarded, args, keywords or {})
        self.active.remove(method)

    def scan_method(self, method, forwarded, args, keywords):
        function = method.function
        params = list(signature(function).parameters.values())
        receiver = params.pop(0).name if method.bound and params else None
        positional = [p.name for p in params if p.kind in _POSITIONAL]
        named = {p.name for p in params if p.kind in _KEYWORD}
        supplied = dict(zip(positional, args)) | keywords
        self.read(forwarded, *(named - supplied.keys()))
        if (function.__module__ or "").partition(".")[0] == "transformers":
            self.native(
                method, forwarded, supplied.get(positional[0]) if positional else None
            )
            return
        try:
            definition = ast.parse(dedent(getsource(function))).body[0]
        except (OSError, TypeError, SyntaxError, IndexError):
            return
        if isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scope = {
                name: value
                for name, value in supplied.items()
                if isinstance(value, _Mapping)
            }
            if definition.args.kwarg:
                rest = forwarded.edit(named, remove=True).edit(keywords.keys() - named)
                scope[definition.args.kwarg.arg] = rest
            _Reads(self, method, receiver, scope).block(definition.body)

    def native(self, method, forwarded, data):
        cls, name = method.cls, method.function.__name__
        if cls is None:
            return
        if name == "from_pretrained":
            if self.config:
                self.scan(_method(cls, "get_config_dict"), forwarded, (None,))
                self.scan(_method(cls, "from_dict"), forwarded, (self.metadata,))
            else:
                self.scan(
                    _method(cls, "_from_pretrained"), forwarded, (None, None, None)
                )
        elif name == "from_dict" and self.config:
            data = data if isinstance(data, _Mapping) else self.metadata
            self.scan(_method(cls, "__init__"), _Mapping(keys=data.keys))
            attributes = set(data.keys) | self.attributes.get(cls, set())
            attributes.update(
                key
                for base in cls.__mro__
                for key, value in vars(base).items()
                if not key.startswith("_") and not callable(value)
            )
            aliases = getattr(cls, "attribute_map", {})
            attributes = {aliases.get(key, key) for key in attributes}
            overrides = {key for key, target in aliases.items() if target in attributes}
            self.read(forwarded, *(attributes | overrides))
        elif name in {"_from_pretrained", "__init__"}:
            after = method.owner if name == "__init__" else None
            self.scan(_method(cls, "__init__", after=after), forwarded)


class _Reads(ast.NodeVisitor):
    def __init__(self, fields, method, receiver, scope):
        self.fields = fields
        self.method = method
        self.receiver = receiver
        self.scope = scope
        if receiver:
            self.scope[receiver] = method.cls

    def block(self, statements):
        for node in statements:
            self.visit(node)
            if isinstance(node, (ast.Return, ast.Raise)):
                break

    def mapping(self, node):
        if isinstance(node, ast.Name):
            value = self.scope.get(node.id)
            return value if isinstance(value, _Mapping) else None
        if isinstance(node, ast.Dict):
            result = _Mapping()
            for key, value in zip(node.keys, node.values):
                if key is None:
                    result = result.overlay(self.mapping(value) or _Mapping())
                elif _key(key) is not None:
                    result = result.edit({_key(key)})
            return result
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            left, right = self.mapping(node.left), self.mapping(node.right)
            if left is not None and right is not None:
                return left.overlay(right)
        if isinstance(node, ast.Call):
            function = node.func
            if (
                isinstance(function, ast.Name)
                and function.id == "dict"
                and len(node.args) <= 1
            ):
                base = self.mapping(node.args[0]) if node.args else _Mapping()
                if base is not None:
                    return self.unpack(node.keywords, _Mapping(*base))
            if isinstance(function, ast.Attribute) and function.attr == "copy":
                base = self.mapping(function.value)
                if base is not None and not (node.args or node.keywords):
                    return _Mapping(*base)
        return None

    def unpack(self, keywords, mapping=_Mapping()):
        for item in keywords:
            if item.arg is None:
                mapping = mapping.overlay(self.mapping(item.value) or _Mapping())
            else:
                mapping = mapping.edit({item.arg})
        return mapping

    def update(self, mapping, key, *, remove=False):
        if mapping is not None and key is not None:
            self.replace_mapping(mapping, mapping.edit({key}, remove=remove))

    def replace_mapping(self, original, edited):
        for name, value in self.scope.items():
            if value is original:
                self.scope[name] = edited

    def name(self, node):
        if isinstance(node, ast.Name):
            return self.scope.get(
                node.id, self.method.function.__globals__.get(node.id)
            )
        return None

    def resolve(self, node, receiver=None):
        if isinstance(node, ast.Name):
            value = self.name(node)
            if isinstance(value, _Method):
                return value
            if isinstance(value, type):
                return _method(value, "__init__")
            return _Method(unwrap(value)) if isfunction(value) else None
        if isinstance(node, ast.Attribute):
            owner = node.value
            if node.attr == "__func__" and isinstance(owner, ast.Attribute):
                method = self.resolve(owner)
                if (
                    method is not None
                    and method.owner is not None
                    and isinstance(receiver, type)
                    and method.cls in receiver.__mro__
                    and isinstance(vars(method.owner).get(owner.attr), classmethod)
                ):
                    return method._replace(cls=receiver)
                return None
            if isinstance(owner, ast.Call) and isinstance(owner.func, ast.Name):
                if owner.func.id == "super":
                    cls, start = self.method.cls, self.method.owner
                    if len(owner.args) == 2:
                        start, cls = map(self.name, owner.args)
                    if isinstance(cls, type) and isinstance(start, type):
                        return _method(cls, node.attr, after=start)
            cls = self.name(owner)
            return _method(cls, node.attr) if isinstance(cls, type) else None
        return None

    def visit_Call(self, node):
        self.generic_visit(node)
        function = node.func
        if isinstance(function, ast.Attribute):
            mapping = self.mapping(function.value)
            if (
                mapping is not None
                and function.attr == "update"
                and len(node.args) <= 1
            ):
                source = self.mapping(node.args[0]) if node.args else None
                edited = self.unpack(
                    node.keywords, mapping.overlay(source) if source else mapping
                )
                self.replace_mapping(mapping, edited)
                return
            if (
                mapping is not None
                and node.args
                and function.attr in ("get", "pop", "setdefault")
            ):
                key = _key(node.args[0])
                self.fields.read(mapping, key)
                if function.attr == "pop":
                    self.update(mapping, key, remove=True)
                return
        if (
            isinstance(function, ast.Name)
            and function.id == "setattr"
            and len(node.args) == 3
        ):
            self.attribute(node.args[0], _key(node.args[1]))
            return
        explicit = isinstance(function, ast.Attribute) and function.attr == "__func__"
        receiver = self.name(node.args[0]) if explicit and node.args else None
        method = self.resolve(function, receiver)
        if method is None:
            return
        forwarded = self.unpack(item for item in node.keywords if item.arg is None)
        args = tuple(map(self.mapping, node.args[1:] if explicit else node.args))
        keywords = {
            item.arg: self.mapping(item.value) for item in node.keywords if item.arg
        }
        has_mapping = forwarded.forwarded or any((*args, *keywords.values()))
        if has_mapping or method.cls and method.function.__name__ == "__init__":
            self.fields.scan(method, forwarded, args, keywords)

    def visit_Subscript(self, node):
        self.generic_visit(node)
        mapping = self.mapping(node.value)
        if mapping is not None and isinstance(node.ctx, (ast.Load, ast.Del)):
            self.fields.read(mapping, _key(node.slice))
            if isinstance(node.ctx, ast.Del):
                self.update(mapping, _key(node.slice), remove=True)

    def test(self, node, valid=None):
        if valid is True and self.isolation_assert(node):
            return
        if isinstance(node, ast.Compare):
            self.visit_Compare(node, valid)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            self.test(node.operand, None if valid is None else not valid)
        elif isinstance(node, ast.BoolOp):
            for value in node.values:
                self.test(value, valid)
                if isinstance(value, ast.Constant) and bool(value.value) == isinstance(
                    node.op, ast.Or
                ):
                    break
        else:
            self.visit(node)

    def visit_Compare(self, node, valid=None):
        self.generic_visit(node)
        if not _compares(node, (ast.In, ast.NotIn)):
            return
        if valid is not None and valid != isinstance(node.ops[0], ast.In):
            return
        target = node.comparators[0]
        if (
            isinstance(target, ast.Call)
            and getattr(target.func, "attr", None) == "keys"
        ):
            target = target.func.value
        mapping = self.mapping(target)
        if mapping is not None:
            self.fields.read(mapping, _key(node.left))

    def isolation_assert(self, node):
        missing = None
        if (
            isinstance(node, ast.BoolOp)
            and isinstance(node.op, ast.Or)
            and len(node.values) == 2
        ):
            missing, node = node.values
            if not _compares(missing, ast.NotIn):
                return False
        if _compares(node, ast.Is) and isinstance(node.comparators[0], ast.Constant):
            if node.comparators[0].value is not None:
                return False
            access = node.left
        elif (
            missing is None
            and isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.Not)
        ):
            access = node.operand
        else:
            return False
        if isinstance(access, ast.Subscript) and missing is not None:
            receiver, key = access.value, _key(access.slice)
        elif isinstance(access, ast.Call) and isinstance(access.func, ast.Attribute):
            if (
                access.func.attr != "get"
                or access.keywords
                or not 1 <= len(access.args) <= 2
            ):
                return False
            if len(access.args) == 2 and not (
                isinstance(access.args[1], ast.Constant)
                and access.args[1].value is None
            ):
                return False
            receiver, key = access.func.value, _key(access.args[0])
        else:
            return False
        if key is None or not isinstance(receiver, ast.Name):
            return False
        mapping = self.mapping(receiver)
        return mapping is not None and (
            missing is None
            or (
                key == _key(missing.left)
                and self.mapping(missing.comparators[0]) is mapping
            )
        )

    def visit_BoolOp(self, node):
        self.test(node)

    def visit_Assert(self, node):
        self.test(node.test, True)

    def visit_If(self, node):
        self.test(node.test, False if _raises_assertion(node.body) else None)
        if isinstance(node.test, ast.Constant):
            self.block(node.body if node.test.value else node.orelse)
        else:
            original = self.scope.copy()
            self.block(node.body)
            self.scope = original.copy()
            self.block(node.orelse)
            self.scope = original

    def attribute(self, receiver, name):
        if not self.fields.config or self.method.function.__name__ != "__init__":
            return
        if (
            name is not None
            and isinstance(receiver, ast.Name)
            and receiver.id == self.receiver
        ):
            self.fields.attributes.setdefault(self.method.cls, set()).add(name)

    def visit_Assign(self, node):
        if node.value is None:
            return
        self.visit(node.value)
        alias = self.mapping(node.value) or self.resolve(node.value)
        targets = node.targets if isinstance(node, ast.Assign) else (node.target,)
        for target in targets:
            if isinstance(target, ast.Name):
                self.scope[target.id] = alias
            elif isinstance(target, ast.Subscript):
                self.update(self.mapping(target.value), _key(target.slice))
            elif isinstance(target, ast.Attribute):
                self.attribute(target.value, target.attr)

    visit_AnnAssign = visit_Assign

    def visit_FunctionDef(self, node):
        self.scope[node.name] = None

    visit_AsyncFunctionDef = visit_ClassDef = visit_FunctionDef

    def visit_Lambda(self, node):
        pass

    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = visit_Lambda
    visit_For = visit_AsyncFor = visit_While = visit_Try = visit_TryStar = visit_Lambda
    visit_Match = visit_With = visit_AsyncWith = visit_Lambda


def _kwargs_lookup_keys(method):
    fields = _Fields()
    fields.scan(_Method(unwrap(method)), _Mapping(forwarded=True))
    return fields.names


def _loader_fields(cls, *, config=False, entry="from_pretrained", metadata=()):
    fields = _Fields(config, metadata)
    args = (fields.metadata if entry == "from_dict" else None,)
    fields.scan(_method(cls, entry), _Mapping(forwarded=True), args)
    return fields.names
