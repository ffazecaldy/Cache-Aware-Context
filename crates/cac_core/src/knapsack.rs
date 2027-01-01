//! Knapsack helper kept separate from the PyO3 wrapper so the DP table can be unit-tested inside the crate.

#[allow(dead_code)]
pub fn solve(weights: &[usize], values: &[f64], capacity: usize) -> f64 {
    let mut previous = vec![0.0f64; capacity + 1];
    for (i, &weight) in weights.iter().enumerate() {
        let utility = values[i];
        let mut current = previous.clone();
        for c in weight..=capacity {
            let candidate = previous[c - weight] + utility;
            if candidate > current[c] {
                current[c] = candidate;
            }
        }
        previous = current;
    }
    previous[capacity]
}
