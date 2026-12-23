// EX09 - Dijkstra sur graphe pathologique & cas limites (20_000 sommets, 14 sources) - Rust.

use std::time::Instant;

const V: usize = 20_000;
const ACTIVE_V: usize = 19_500;
const INF: u64 = 0xFFFFFFFFFFFFFFFF;
const MULT: u64 = 2685821657736338717;

fn build_pathological_graph() -> Vec<Vec<(usize, u64)>> {
    let mut adj: Vec<Vec<(usize, u64)>> = vec![Vec::new(); V];
    let mut state: u64 = 0xCAFEBABE12345678;

    for u in 0..ACTIVE_V {
        if u + 1 < ACTIVE_V {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let r = state.wrapping_mul(MULT);
            adj[u].push((u + 1, 1 + (r % 50)));
        }
        if u % 25 == 0 {
            adj[u].push((u, 0));
            adj[u].push((u, 7));
            if u + 2 < ACTIVE_V {
                adj[u].push((u + 1, 0));
                adj[u + 1].push((u + 2, 0));
                adj[u + 2].push((u, 0));
            }
        }
        if u % 15 == 0 && u + 17 < ACTIVE_V {
            for &w in &[500u64, 250, 80, 15, 2] {
                adj[u].push((u + 17, w));
            }
        }
        for _ in 0..4 {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let r = state.wrapping_mul(MULT);
            let v = (r % (ACTIVE_V as u64)) as usize;
            let w = (r >> 32) % 200;
            adj[u].push((v, w));
        }
    }

    let huge = INF - 1000;
    for u in 19_400..(ACTIVE_V - 1) {
        adj[u].push((u + 1, huge));
    }

    adj[19_600].push((19_601, 0));
    adj[19_601].push((19_600, 0));

    adj
}

#[inline]
fn less_pair(a: (u64, usize), b: (u64, usize)) -> bool {
    a.0 < b.0 || (a.0 == b.0 && a.1 < b.1)
}

fn heap_push(heap: &mut Vec<(u64, usize)>, item: (u64, usize)) {
    heap.push(item);
    let mut idx = heap.len() - 1;
    while idx > 0 {
        let parent = (idx - 1) >> 1;
        if less_pair(item, heap[parent]) {
            heap[idx] = heap[parent];
            idx = parent;
        } else {
            break;
        }
    }
    heap[idx] = item;
}

fn heap_pop(heap: &mut Vec<(u64, usize)>) -> (u64, usize) {
    let top = heap[0];
    let last = heap.pop().unwrap();
    let n = heap.len();
    if n > 0 {
        let mut idx = 0usize;
        let half = n >> 1;
        while idx < half {
            let left = (idx << 1) + 1;
            let right = left + 1;
            let mut smallest = left;
            if right < n && less_pair(heap[right], heap[left]) {
                smallest = right;
            }
            if less_pair(heap[smallest], last) {
                heap[idx] = heap[smallest];
                idx = smallest;
            } else {
                break;
            }
        }
        heap[idx] = last;
    }
    top
}

fn run_dijkstra(adj: &[Vec<(usize, u64)>], start: usize) -> (Vec<u64>, u64) {
    let mut dist = vec![INF; adj.len()];
    dist[start] = 0;
    let mut heap: Vec<(u64, usize)> = Vec::with_capacity(1024);
    heap.push((0, start));
    let mut stale: u64 = 0;

    while !heap.is_empty() {
        let (d, u) = heap_pop(&mut heap);
        if d > dist[u] {
            stale += 1;
            continue;
        }
        if d == INF {
            continue;
        }
        for &(v, w) in &adj[u] {
            let nd = d.saturating_add(w);
            if nd < dist[v] {
                dist[v] = nd;
                heap_push(&mut heap, (nd, v));
            }
        }
    }
    (dist, stale)
}

fn main() {
    let adj = build_pathological_graph();
    let mut sources: Vec<usize> = (0..13).map(|s| s * 1500).collect();
    sources.push(19_600);

    let t0 = Instant::now();
    let mut total_reachable: u64 = 0;
    let mut total_stale: u64 = 0;
    let mut h: u64 = 0xCBF29CE484222325;

    for &src in &sources {
        let (dist, stale) = run_dijkstra(&adj, src);
        total_stale += stale;
        for &d in &dist {
            if d < INF {
                total_reachable += 1;
            }
            h = (h ^ d).wrapping_mul(0x100000001B3);
        }
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!(
        "RESULT|exercise=ex09_dijkstra_pathological|lang=rust|elapsed_ms={:.6}|checksum={}:{}:{:016x}",
        elapsed_ms, total_reachable, total_stale, h
    );
}
