from __future__ import annotations
from collections.abc import Sequence as ABCSequence


class _RadixNode:
    __slots__ = ("children", "parent", "key", "value", "ref_count")

    def __init__(
            self,
            *,
            parent: _RadixNode | None = None,
            key: tuple[int, ...] = (),
            value: tuple[int, ...] = (),
            ref_count: int = 0
    ):
        self.children: dict[int, _RadixNode] = {}
        self.parent = parent
        self.key = key
        self.value = value
        self.ref_count = ref_count


def _prefix_len(A: ABCSequence, B: ABCSequence) -> int:
    m = min(len(A), len(B))

    n = 0
    while n < m:
        if A[n] != B[n]:
            break
        n += 1

    return n


class RadixTree:
    def __init__(self):
        self.root = _RadixNode(ref_count=1)

    def _add(self, parent: _RadixNode, key: tuple[int, ...], value: tuple[int, ...]) -> _RadixNode:
        new_node = _RadixNode(
            parent=parent,
            key=key,
            value=value
        )
        parent.children[key[0]] = new_node
        return new_node

    def _split(self, node: _RadixNode, split_at: int) -> _RadixNode:
        new_node = _RadixNode(
            parent=node.parent,
            key=node.key[:split_at],
            value=node.value[:split_at],
            ref_count=node.ref_count
        )

        node.key = node.key[split_at:]
        node.value = node.value[split_at:]
        node.parent = new_node

        new_node.children[node.key[0]] = node
        if new_node.parent is not None and new_node.key:
            new_node.parent.children[new_node.key[0]] = new_node

        return new_node

    def insert(self, key: list[int], value: list[int]) -> _RadixNode:
        if not key:
            return self.root

        node = self.root
        child_key = key[0]
        while key and child_key in node.children:
            child = node.children[child_key]

            common = _prefix_len(child.key, key)
            key = key[common:]
            value = value[common:]

            child_key = key[0] if key else -1
            if common < len(child.key):
                node = self._split(child, common)
                break

            node = child

        if key:
            return self._add(node, tuple(key), tuple(value))

        return node

    def match_prefix(self, key: list[int]) -> tuple[list[int], _RadixNode]:
        if not key:
            return [], self.root

        values = []
        node = self.root
        child_key = key[0]

        while key and child_key in node.children:
            child = node.children[child_key]
            common = _prefix_len(child.key, key)

            if common < len(child.key):
                new_node = self._split(node, common)
                values.extend(new_node.value)
                return values, new_node

            values.extend(child.value[:common])
            key = key[common:]
            child_key = key[0] if key else -1
            node = child

        return values, node

    def inc_ref(self, node: _RadixNode):
        while node is not self.root:
            node.ref_count += 1
            node = node.parent or self.root

    def dec_ref(self, node: _RadixNode):
        while node is not self.root:
            node.ref_count -= 1
            node = node.parent or self.root
