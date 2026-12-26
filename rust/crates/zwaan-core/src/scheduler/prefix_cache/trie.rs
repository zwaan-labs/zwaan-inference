//! Compressed radix trie node storage, hashing, edge splitting, and pruning.

use super::types::PrefixCacheCompatKey;
use std::collections::HashMap;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

pub(super) struct TrieNode {
    pub(super) parent: Option<u64>,
    pub(super) edge_tokens: Vec<i32>,
    pub(super) depth_tokens: usize,
    pub(super) children: HashMap<u64, Vec<u64>>,
    pub(super) entries: Vec<u64>,
}

pub(super) fn default_token_hash(tok: i32) -> u64 {
    crate::hw_discovery::fnv1a_64_bytes(&tok.to_le_bytes())
}

pub(super) fn fnv1a_str(h: &mut u64, s: &str) {
    for &b in s.as_bytes() {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(FNV_PRIME);
    }
    *h ^= 0xff;
    *h = h.wrapping_mul(FNV_PRIME);
}

pub(super) fn default_compat_hash(k: &PrefixCacheCompatKey) -> u64 {
    let mut h = FNV_OFFSET;
    fnv1a_str(&mut h, &k.isolation_domain);
    fnv1a_str(&mut h, &k.model_sha256);
    fnv1a_str(&mut h, &k.model_revision);
    fnv1a_str(&mut h, &k.tokenizer_sha256);
    fnv1a_str(&mut h, &k.arch_kind);
    fnv1a_str(&mut h, &k.adapter_id);
    fnv1a_str(&mut h, &k.rope_config_digest);
    fnv1a_str(&mut h, &k.kv_dtype_k);
    fnv1a_str(&mut h, &k.kv_dtype_v);
    fnv1a_str(&mut h, &k.exec_config_digest);
    for b in k.block_size.to_le_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    fnv1a_str(&mut h, &k.position_semantics);
    h
}

#[inline]
pub(super) fn common_prefix_len(a: &[i32], b: &[i32]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0usize;
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

#[inline]
pub(super) fn align_down(len: usize, align_to_block: bool, block_size: u32) -> usize {
    if align_to_block && block_size > 1 {
        let bs = block_size as usize;
        (len / bs) * bs
    } else {
        len
    }
}

#[inline]
pub(super) fn blocks_for(tokens: usize, block_size: u32) -> usize {
    if tokens == 0 {
        0
    } else if block_size > 1 {
        tokens.div_ceil(block_size as usize)
    } else {
        tokens
    }
}

/// Compressed radix trie storing shared exact token-ID edges.
pub(super) struct RadixTrie {
    pub(super) nodes: HashMap<u64, TrieNode>,
    next_node_id: u64,
    pub(super) token_hash_fn: fn(i32) -> u64,
}

impl RadixTrie {
    pub(super) fn new() -> Self {
        let mut nodes = HashMap::new();
        nodes.insert(
            0,
            TrieNode {
                parent: None,
                edge_tokens: Vec::new(),
                depth_tokens: 0,
                children: HashMap::new(),
                entries: Vec::new(),
            },
        );
        Self {
            nodes,
            next_node_id: 1,
            token_hash_fn: default_token_hash,
        }
    }

    pub(super) fn clear(&mut self) {
        self.nodes.clear();
        self.nodes.insert(
            0,
            TrieNode {
                parent: None,
                edge_tokens: Vec::new(),
                depth_tokens: 0,
                children: HashMap::new(),
                entries: Vec::new(),
            },
        );
    }

    pub(super) fn collect_subtree_entries(&self, node_id: u64, out: &mut Vec<u64>) {
        let Some(node) = self.nodes.get(&node_id) else {
            return;
        };
        out.extend_from_slice(&node.entries);
        for bucket in node.children.values() {
            for &cid in bucket {
                self.collect_subtree_entries(cid, out);
            }
        }
    }

    pub(super) fn insert_path(&mut self, tokens: &[i32]) -> u64 {
        let mut cur = 0u64;
        let mut pos = 0usize;
        while pos < tokens.len() {
            let h = (self.token_hash_fn)(tokens[pos]);
            let mut match_info: Option<(u64, usize, usize)> = None;
            if let Some(bucket) = self.nodes[&cur].children.get(&h) {
                for &cid in bucket {
                    let edge = &self.nodes[&cid].edge_tokens;
                    let lcp = common_prefix_len(edge, &tokens[pos..]);
                    if lcp > 0 {
                        match_info = Some((cid, lcp, edge.len()));
                        break;
                    }
                }
            }
            let Some((cid, lcp, edge_len)) = match_info else {
                let leaf_id = self.next_node_id;
                self.next_node_id = self.next_node_id.saturating_add(1);
                let depth = self.nodes[&cur].depth_tokens + (tokens.len() - pos);
                self.nodes.insert(
                    leaf_id,
                    TrieNode {
                        parent: Some(cur),
                        edge_tokens: tokens[pos..].to_vec(),
                        depth_tokens: depth,
                        children: HashMap::new(),
                        entries: Vec::new(),
                    },
                );
                self.nodes
                    .get_mut(&cur)
                    .expect("parent node exists")
                    .children
                    .entry(h)
                    .or_default()
                    .push(leaf_id);
                return leaf_id;
            };
            if lcp == edge_len {
                cur = cid;
                pos += lcp;
                continue;
            }
            let mid_id = self.next_node_id;
            self.next_node_id = self.next_node_id.saturating_add(1);
            let old_edge = {
                let node = self.nodes.get_mut(&cid).expect("child node exists");
                std::mem::take(&mut node.edge_tokens)
            };
            let prefix_edge = old_edge[..lcp].to_vec();
            let suffix_edge = old_edge[lcp..].to_vec();
            let mid_depth = self.nodes[&cur].depth_tokens + lcp;
            let suffix_hash = (self.token_hash_fn)(suffix_edge[0]);

            let mut mid_children = HashMap::new();
            mid_children.insert(suffix_hash, vec![cid]);
            self.nodes.insert(
                mid_id,
                TrieNode {
                    parent: Some(cur),
                    edge_tokens: prefix_edge,
                    depth_tokens: mid_depth,
                    children: mid_children,
                    entries: Vec::new(),
                },
            );
            if let Some(child_node) = self.nodes.get_mut(&cid) {
                child_node.parent = Some(mid_id);
                child_node.edge_tokens = suffix_edge;
            }
            if let Some(parent_bucket) = self
                .nodes
                .get_mut(&cur)
                .expect("parent node exists")
                .children
                .get_mut(&h)
            {
                if let Some(slot) = parent_bucket.iter_mut().find(|id| **id == cid) {
                    *slot = mid_id;
                }
            }
            cur = mid_id;
            pos += lcp;
        }
        cur
    }

    pub(super) fn prune_and_compress(&mut self, start_node: u64) {
        let mut cur = start_node;
        while cur != 0 {
            let (parent, empty_entries, child_count) = match self.nodes.get(&cur) {
                Some(n) => (
                    n.parent,
                    n.entries.is_empty(),
                    n.children.values().map(Vec::len).sum::<usize>(),
                ),
                None => break,
            };
            if !empty_entries {
                break;
            }
            if child_count == 0 {
                let removed = self.nodes.remove(&cur).expect("node exists");
                let h = (self.token_hash_fn)(removed.edge_tokens[0]);
                if let Some(pid) = parent {
                    if let Some(pnode) = self.nodes.get_mut(&pid) {
                        let remove_bucket = if let Some(b) = pnode.children.get_mut(&h) {
                            b.retain(|&id| id != cur);
                            b.is_empty()
                        } else {
                            false
                        };
                        if remove_bucket {
                            pnode.children.remove(&h);
                        }
                    }
                    cur = pid;
                    continue;
                }
                break;
            }
            if child_count == 1 {
                let removed = self.nodes.remove(&cur).expect("node exists");
                let only_child_id = removed
                    .children
                    .values()
                    .flat_map(|v| v.iter().copied())
                    .next()
                    .expect("single child");
                let mut merged_edge = removed.edge_tokens;
                let h = (self.token_hash_fn)(merged_edge[0]);
                if let Some(child) = self.nodes.get_mut(&only_child_id) {
                    merged_edge.extend_from_slice(&child.edge_tokens);
                    child.edge_tokens = merged_edge;
                    child.parent = parent;
                }
                if let Some(pid) = parent {
                    if let Some(b) = self
                        .nodes
                        .get_mut(&pid)
                        .expect("parent exists")
                        .children
                        .get_mut(&h)
                    {
                        if let Some(slot) = b.iter_mut().find(|id| **id == cur) {
                            *slot = only_child_id;
                        }
                    }
                }
            }
            break;
        }
    }

    pub(super) fn reconstruct_from_node(&self, mut node_id: u64) -> Option<Vec<i32>> {
        let mut chunks: Vec<&[i32]> = Vec::new();
        let mut total = 0usize;
        while node_id != 0 {
            let node = self.nodes.get(&node_id)?;
            chunks.push(&node.edge_tokens);
            total += node.edge_tokens.len();
            node_id = node.parent?;
        }
        let mut out = Vec::with_capacity(total);
        for chunk in chunks.into_iter().rev() {
            out.extend_from_slice(chunk);
        }
        Some(out)
    }
}
