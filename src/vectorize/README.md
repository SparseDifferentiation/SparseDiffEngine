# Vectorization pass

A loop in user code leaves many small expressions that look alike, for example
the terms of `cos(x[0]) + ... + cos(x[n-1])`. The pass replaces them by one
vectorized expression, here `sum(cos(x))`. The public entry point is in
`include/vectorize.h`.

This folder splits the pass into a few parts. Each part has a header that
describes what it offers.

## graph.h

A record of the expression graph as it was before the pass changed anything.
The pass rewires the graph while it works, so it needs a stable picture of the
original to look things up in.

Every node gets an id from 1 to n, with children before parents. For an id you
can ask for:

- the node itself (`graph_node`);
- the ids of its children (`graph_child_ids`);
- its sig, a number that is equal for nodes with the same structure, such as
  `cos(x[0])` and `cos(x[7])` (`graph_sig`);
- its sources, a number that is equal for nodes that read from the same arrays
  (`graph_sources`);
- the terms of the sum that starts at it, if one does
  (`graph_sum_term_ids`). This is how `a + b + c + ...`, stored as nested
  binary adds, is seen as one list of terms.

`graph_root_id` gives the id of each root.

## partition.h

Splits a list of n items into groups. It knows nothing about expressions: each
item is given by two numbers, a key and a subkey, and the answer is groups of
item indices. A group is either a single item or at least
`VECTORIZE_MIN_GROUP` items.

There are two ways to ask, depending on the list:

- `new_partition_fixed_order` for lists whose order matters. Only neighbours
  with the same key can form a group.
- `new_partition_free_order` for lists that can be reordered. Items with the
  same key and subkey form a group wherever they are in the list, and groups
  that are too small are pooled by key alone.

Read the result with `partition_n_groups` and `partition_group`.

`rewrite.c` uses the sig of a node as its key and the sources as its subkey. A
group of one item is left alone, and for a larger group it asks the
concatenator for one node. The args of an hstack are a fixed-order list, and
the terms of a sum are a free-order list. For the args of an hstack the
concatenator may answer that no rule fits, and then the items of the group stay
as they are.

The constraints are a free-order list too, but their rows must keep their
order. If merging moves rows, the pieces are stacked and an index over the
stack puts the rows back, so the constraints become one root. As for the args
of an hstack, a group that no rule fits stays as it is.

## concat.h

Builds the merged node. Given k nodes, it returns one node that computes all of
them stacked together.

- `concat_nodes` always returns a node. It uses a rule if one fits the nodes
  (for example, k `cos` nodes become one `cos` over the stacked children) and
  falls back to a plain hstack otherwise. Asking twice for the same k nodes
  gives the same node back, so shared subexpressions stay shared.
- `try_concat_nodes` returns a node only if a rule fits, and `NULL`
  otherwise. Use it when an hstack would be no improvement.

The rules themselves, one per kind of atom, live in `rules.c`.

## utils.h

Small helpers used by more than one part: `hash_combine`, `is_constant`,
`as_shape`, and `n_child_slots` with `child_slot`, which go through the
children of a node whether it is an hstack or not.

## How the parts fit together

`rewrite.c` drives everything and is the only file that uses the other parts:

1. Record the graph (`new_graph`).
2. Visit the nodes in id order. For each list found (the terms of a chain, the
   args of an hstack, and finally the roots), get the items' sigs and sources
   from the graph record and ask for a partition of the list, with the sigs as
   keys and the sources as subkeys.
3. For each group to merge, ask the concatenator for one node.
4. Put the results back into the graph.

The graph record, the partition and the concatenator do not know about each
other.

`rewrite.c` also has `count_nodes`, the size of a graph as the graph record
counts it. `new_problem` stores it in the problem's stats before and after the
pass (`n_nodes`, `n_nodes_vectorized`), so a caller can tell what the pass did.
