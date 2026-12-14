# The vectorization pass

A loop in the user's code leaves many small expressions that look alike: the
terms of a chain of adds, the args of an hstack, or a list of constraints. The
pass replaces k of them by one expression that computes their concatenation.
The example used below:

    cos(x[0]) + ... + cos(x[n-1])   ->   sum(cos(x))

The API, the ownership of the roots and a short version of the design are in
`include/vectorize.h`. This file explains how the code is organised.

## The files

| File | What it holds |
|---|---|
| `pass.c` | The pass over the graph: which nodes to merge |
| `rules.c` | The rules: how k nodes of one kind become one node |
| `concat_cache.c` | The table of the concatenations built so far |
| `vectorize_internal.h` | The declarations the three files share |

## The phases

`vectorize_exprs`, at the end of `pass.c`, runs five steps in order.

1. **Number the nodes** (`number_roots`, `number_nodes`, `record_node`). The
   graph is walked children first. Each node gets a number and a `Node_info`
   record with its signature, its sources and its number of parents (see
   Detection).
2. **Mark the chains of adds** (`mark_chains`). An add whose only parent is an
   add belongs to that parent's chain. This turns a deep tree of binary adds
   into one flat list of terms. An add with two parents is not flattened into
   them: it starts a chain of its own and is one term of each chain that uses
   it.
3. **Rewrite each node, children first** (`rewrite_nodes`). Every node gets a
   replacement. It is the node itself, with its child pointers redirected to
   its children's replacements, unless the node is one of two kinds of site:
   - the head of a chain of adds (`rewrite_chain`);
   - an hstack (`rewrite_hstack`).
4. **Replace the roots** (`replace_roots`). The list of constraints is the
   third kind of site: runs of constraints that look alike become one vector
   constraint.
5. **Clean up** (`end_pass`). The pass drops the references it held, which
   frees everything that was replaced.

## Detection

Detection is done by hashing. The hashes only propose what to merge; the rules
decide.

- **Signature.** A hash of the node's atom type, its shape and its children's
  signatures, but of no data (indices, constant values). `cos(x[3])`,
  `cos(x[7])` and `cos(y[2])` have the same signature; `exp(x[3])` has another.
- **Sources.** A second hash, of the arrays that the subtree's index nodes read
  from. It separates `cos(x[i])` from `cos(y[i])`, so that each loop becomes a
  group of its own.
- **Chains** (`group_terms`). The order of the terms of a sum is free, so the
  terms are sorted by signature and sources. A run of at least
  `VECTORIZE_MIN_GROUP` terms with the same signature and sources is a group.
  The smaller runs of one signature are pooled into one group.
- **Hstack args and constraints.** Their order matters, so only runs of
  neighbours with the same signature are merged.
- **The rules check the nodes themselves** (same atom, same shape, same
  exponent for powers, ...) before they merge them. Two different nodes with
  the same hash are therefore harmless: the rule declines, and the nodes are
  left alone or put in an hstack.

## The rules

`rules.c` answers one question: given k nodes of one kind, which single node
computes their concatenation? `vec_try_concat` picks the rule by the type of
the atom.

| Kind of node | Rule | Result |
|---|---|---|
| Elementwise atom (cos, exp, add, multiply, power, ...) | `concat_elementwise` | The same atom over the concatenation of the children |
| Index nodes (`x[i]`) | `concat_index` | One gather, or the array itself when the entries are all of it, in order |
| Constants | `concat_constants` | One constant |
| Full sums | `concat_sums` | The column sums of the children, laid out side by side |
| Multiplications by constants | `concat_const_mults` | One multiplication, by the vector of the coefficients |
| The same scalar node k times | in `vec_try_concat` | A broadcast |
| Anything else | none | `NULL`: the caller falls back to an hstack |

The elementwise rule is the core of the pass:

    concat_j f(a_j) = f(concat_j a_j)

It pushes the concatenation one level down. The index and constant rules end
the recursion at the leaves.

To support a new kind of atom, write its rule in `rules.c` and call it from
`vec_try_concat`. The univariate atoms built on `new_elementwise` need nothing.

## Where the new tree is built

The new nodes are built top down, by a recursion between `pass.c` and
`rules.c` that starts at each group found in step 3.

- `vec_concat` (`pass.c`) looks in the cache for a concatenation of exactly
  these k nodes. If there is none it calls `vec_try_concat`, and if no rule
  applies it builds an hstack of the k nodes.
- `vec_try_concat` (`rules.c`) builds the new node. For that node's children it
  calls `vec_concat` on the k nodes' children.

On the example:

1. `rewrite_chain` finds one group, the n terms `cos(x[i])`, and passes it to
   `vec_concat` (through `sum_chain_terms`).
2. The elementwise rule asks for the concatenation of the n children `x[i]`.
3. The index rule sees that they are all of `x`, in order, and returns `x`.
4. The elementwise rule returns `cos(x)`.
5. `sum_chain_terms` wraps it in a sum: `sum(cos(x))`.

The cache keeps shared subexpressions shared: asking twice for the
concatenation of the same k nodes returns the same node. Nodes outside every
group are not copied; they are kept, and only their child pointers are
redirected.
