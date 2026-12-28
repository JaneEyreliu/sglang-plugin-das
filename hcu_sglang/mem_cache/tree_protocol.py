from __future__ import annotations

import types
from sglang.srt.mem_cache.unified_cache import unified_tree_core as N
from hcu_sglang.utils.detection import is_hcu

class _TreeMethods:
    def match_prefix(self, params: MatchPrefixParams) -> MatchResult:
        key = params.key
        key, _ = key.maybe_to_bigram_view(self.is_eagle)
        if len(key) == 0:
            return self._empty_match_result
        key = key.page_aligned(self.page_size)
        if len(key) == 0:
            return self._empty_match_result

        return self._match_prefix_helper(
            key, params, return_full_match=params.return_full_match
        )

    def _match_prefix_helper(
        self, key: RadixKey, params: MatchPrefixParams, *, return_full_match: bool = False
    ) -> MatchResult:
        # Non-HiCache mode has only device-resident matches, so the scheduler
        # device anchor follows the best match. In HiCache mode, host-backed
        # nodes can also match, so we separately track the best device-resident
        # match for scheduler prefix indices and locking.
        node = self.root_node
        key_offset = 0
        child_key = key.child_key_at(key_offset, self.page_size)
        value: list[torch.Tensor] = []
        best_match_node = node
        best_match_device_node = node
        best_match_device_value_len = 0
        full_kv_hit_length = 0
        action: Optional[CacheAction | ComponentAction] = None
        separate_device_match = self.enable_hicache
        # A full-only match validates the FULL component alone; the host's _create_match_validators
        # walks every component, so the validators are built here over the components that count.
        match_components = (
            tuple(
                component
                for component in self.components
                if component.component_type == BASE_COMPONENT_TYPE
            )
            if return_full_match
            else self.components
        )
        validators = tuple(
            comp.create_match_validator(match_device_only=not separate_device_match)
            for comp in match_components
        )
        device_validators = (
            tuple(
                comp.create_match_validator(match_device_only=True)
                for comp in match_components
            )
            if separate_device_match
            else validators
        )

        def _all_valid(validators, node):
            return all([validator(node) for validator in validators])

        def _update_best_if_valid(node):
            nonlocal best_match_node
            nonlocal best_match_device_value_len, best_match_device_node
            matched = _all_valid(validators, node)
            if matched:
                best_match_node = node

            if not separate_device_match:
                if matched:
                    best_match_device_value_len = len(value)
                    best_match_device_node = node
                return
            if _all_valid(device_validators, node):
                best_match_device_value_len = len(value)
                best_match_device_node = node

        while key_offset < len(key) and child_key in node.children:
            child = node.children[child_key]

            # HiCache: dead node (evicted + not backuped) — stop traversal
            if child.evicted and not child.backuped:
                break

            prefix_len = child.key.match_at(key, key_offset, page_size=self.page_size)
            full_kv_hit_length += prefix_len
            if prefix_len < len(child.key):
                node, action = self._split_node(child.key, child, prefix_len)
                if not node.evicted:
                    value.append(node.component_data[BASE_COMPONENT_TYPE].value)
                _update_best_if_valid(node)
                break

            if not child.evicted:
                value.append(child.component_data[BASE_COMPONENT_TYPE].value)
            node = child
            _update_best_if_valid(node)
            key_offset += prefix_len
            if key_offset < len(key):
                child_key = key.child_key_at(key_offset, self.page_size)

        return self._match_post_processor(
            params,
            value,
            best_match_node,
            best_match_device_node,
            best_match_device_value_len,
            full_kv_hit_length,
            action,
            last_visited_node_id=node.id if node is not self.root_node else None,
            device_validators=device_validators,
        )

_REGISTERED = False


def register_hooks():
    global _REGISTERED
    if _REGISTERED or not is_hcu():
        return
    # The rebuilt _match_prefix_helper below builds its validators itself; this wrapper
    # only serves callers of the host's entry.
    if hasattr(N.UnifiedTreeCore, "_create_match_validators"):
        native = N.UnifiedTreeCore._create_match_validators

        def create_match_validators(self, params, match_device_only):
            if not getattr(params, "return_full_match", False):
                return native(self, params, match_device_only=match_device_only)
            full = self.components_by_type[N.BASE_COMPONENT_TYPE]
            return (full.create_match_validator(match_device_only=match_device_only),)

        N.UnifiedTreeCore._create_match_validators = create_match_validators
    for name, raw in vars(_TreeMethods).items():
        if not isinstance(raw, types.FunctionType):
            continue
        fn = types.FunctionType(raw.__code__, vars(N), name,
                                raw.__defaults__, raw.__closure__)
        fn.__kwdefaults__ = raw.__kwdefaults__
        fn.__annotations__ = raw.__annotations__
        fn.__qualname__ = N.UnifiedTreeCore.__qualname__ + "." + name
        setattr(N.UnifiedTreeCore, name, fn)
    _REGISTERED = True
