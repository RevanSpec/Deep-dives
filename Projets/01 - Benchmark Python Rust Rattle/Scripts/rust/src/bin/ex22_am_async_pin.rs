use std::future::{poll_fn, Future};
use std::pin::Pin;
use std::task::{Context, Poll, Waker};
use std::time::Instant;

const N_TASKS: usize = 20_000;
const MAX_ROUNDS: usize = 16;

type Task = Pin<Box<dyn Future<Output = u64>>>;

async fn yield_once() {
    let mut yielded = false;
    poll_fn(move |_| {
        if yielded {
            Poll::Ready(())
        } else {
            yielded = true;
            Poll::Pending
        }
    })
    .await
}

async fn worker(id: u64, steps: u32) -> u64 {
    let mut acc: u64 = (id + 1).wrapping_mul(0x9E3779B97F4A7C15);
    let slot = &mut acc;
    let mut s: u32 = 0;
    while s < steps {
        s += 1;
        *slot = (*slot)
            .wrapping_mul(6364136223846793005)
            .wrapping_add((s as u64) ^ id);
        yield_once().await;
    }
    acc
}

fn run_benchmark() -> String {
    let mut tasks: Vec<Task> = Vec::with_capacity(N_TASKS);
    for i in 0..N_TASKS {
        let steps = (4 + (i % 20)) as u32;
        tasks.push(Box::pin(worker(i as u64, steps)));
    }

    let mut context = Context::from_waker(Waker::noop());
    let mut completed: usize = 0;
    let mut total_sum: u64 = 0;
    let mut total_xor: u64 = 0;

    for _ in 0..=MAX_ROUNDS {
        let mut waiting: Vec<Task> = Vec::with_capacity(tasks.len());
        for mut task in tasks {
            match task.as_mut().poll(&mut context) {
                Poll::Ready(val) => {
                    completed += 1;
                    total_sum = total_sum.wrapping_add(val);
                    total_xor ^= val;
                }
                Poll::Pending => waiting.push(task),
            }
        }
        tasks = waiting;
    }

    let cancelled = tasks.len();
    drop(tasks);

    format!("{completed}:{cancelled}:{total_sum:016x}:{total_xor:016x}")
}

fn main() {
    let t0 = Instant::now();
    let checksum = run_benchmark();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "RESULT|exercise=ex22_am_async_pin|lang=rust|elapsed_ms={:.3}|checksum={}",
        elapsed_ms, checksum
    );
}
