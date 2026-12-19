from __future__ import annotations
from collections.abc import Sequence as ABCSequence
import time
from typing_extensions import Self
import heapq


class _RadixNode:
    __slots__ = ("children", "parent", "key", "value", "ref_count", "access_time")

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
        self.access_time = time.monotonic()

    def __lt__(self, other: Self) -> bool:
        return self.access_time < other.access_time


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
        self._block_to_node: dict[int, _RadixNode] = {}

    def _index(self, node: _RadixNode) -> None:
        for bid in node.value:
            self._block_to_node[bid] = node

    def _unindex(self, node: _RadixNode) -> None:
        for bid in node.value:
            if self._block_to_node.get(bid) is node:
                del self._block_to_node[bid]

    def _leaves(self) -> list[_RadixNode]:
        out: list[_RadixNode] = []

        def walk(n: _RadixNode) -> None:
            if not n.children:
                if n is not self.root:
                    out.append(n)
                return
            for c in n.children.values():
                walk(c)

        walk(self.root)
        return out

    def _remove(self, node: _RadixNode) -> None:
        if node.parent is None or not node.key:
            return
        self._unindex(node)
        node.parent.children.pop(node.key[0], None)

    def _add(self, parent: _RadixNode, key: tuple[int, ...], value: tuple[int, ...]) -> _RadixNode:
        new_node = _RadixNode(
            parent=parent,
            key=key,
            value=value
        )
        parent.children[key[0]] = new_node
        self._index(new_node)
        return new_node

    def _split(self, node: _RadixNode, split_at: int) -> _RadixNode:
        self._unindex(node)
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

        self._index(new_node)
        self._index(node)

        return new_node

    def insert(self, key: list[int], value: list[int]) -> tuple[int, _RadixNode]:
        if not key:
            return 0, self.root

        node = self.root
        child_key = key[0]
        matched = 0
        while key and child_key in node.children:
            child = node.children[child_key]
            child.access_time = time.monotonic()

            common = _prefix_len(child.key, key)
            matched += common
            key = key[common:]
            value = value[common:]

            child_key = key[0] if key else -1
            if common < len(child.key):
                node = self._split(child, common)
                break

            node = child
        last = node
        if key:
            last = self._add(node, tuple(key), tuple(value))

        return matched, last

    def match_prefix(self, key: list[int]) -> tuple[list[int], _RadixNode]:
        if not key:
            return [], self.root

        values = []
        node = self.root
        child_key = key[0]

        while key and child_key in node.children:
            child = node.children[child_key]
            child.access_time = time.monotonic()

            common = _prefix_len(child.key, key)
            if common < len(child.key):
                new_node = self._split(child, common)
                values.extend(new_node.value)
                return values, new_node

            values.extend(child.value)
            key = key[common:]
            child_key = key[0] if key else -1
            node = child

        return values, node

    def detach_leaf_for_block(self, block_id: int) -> list[int]:
        node = self._block_to_node.get(block_id)
        if node is None or node is self.root or node.ref_count > 0:
            return []
        freed = list(node.value)
        self._remove(node)
        return freed

    def evict(self, num_slots: int) -> list[int]:
        leaves = self._leaves()
        heapq.heapify(leaves)
        freed: list[int] = []
        while len(freed) < num_slots and leaves:
            node = heapq.heappop(leaves)
            if node is self.root or node.ref_count > 0:
                continue
            freed.extend(node.value)
            parent = node.parent
            self._remove(node)
            if parent is not None and parent is not self.root and not parent.children:
                heapq.heappush(leaves, parent)
        return freed

    def inc_ref(self, node: _RadixNode):
        while node is not self.root:
            node.ref_count += 1
            node = node.parent or self.root

    def dec_ref(self, node: _RadixNode):
        while node is not self.root:
            node.ref_count -= 1
            node = node.parent or self.root
