use rand::Rng;
use std::time::Instant;
use sysinfo::System;
use std::fs::File;
use std::io::Write;

type Matrix = Vec<Vec<f64>>;

fn generate_seeded_matrix(n: usize, seed: u64) -> Matrix {
    use rand::SeedableRng;
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    (0..n)
        .map(|_| (0..n).map(|_| rng.gen::<f64>() * 100.0).collect())
        .collect()
}

fn zero_matrix(n: usize) -> Matrix {
    vec![vec![0.0; n]; n]
}

fn matrix_add(a: &Matrix, b: &Matrix) -> Matrix {
    let n = a.len();
    let mut result = zero_matrix(n);
    for i in 0..n {
        for j in 0..n {
            result[i][j] = a[i][j] + b[i][j];
        }
    }
    result
}

fn matrix_sub(a: &Matrix, b: &Matrix) -> Matrix {
    let n = a.len();
    let mut result = zero_matrix(n);
    for i in 0..n {
        for j in 0..n {
            result[i][j] = a[i][j] - b[i][j];
        }
    }
    result
}

fn pad_to_power_of_2(matrix: &Matrix) -> Matrix {
    let n = matrix.len();
    let mut m = 1;
    while m < n {
        m *= 2;
    }
    if m == n {
        return matrix.clone();
    }

    let mut padded = zero_matrix(m);
    for i in 0..n {
        for j in 0..n {
            padded[i][j] = matrix[i][j];
        }
    }
    padded
}

fn unpad_matrix(matrix: &Matrix, original_size: usize) -> Matrix {
    matrix
        .iter()
        .take(original_size)
        .map(|row| row.iter().take(original_size).cloned().collect())
        .collect()
}

pub fn iterative_multiply(a: &Matrix, b: &Matrix) -> Matrix {
    let n = a.len();
    let mut c = zero_matrix(n);

    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                c[i][j] += a[i][k] * b[k][j];
            }
        }
    }

    c
}

fn split_matrix(matrix: &Matrix) -> (Matrix, Matrix, Matrix, Matrix) {
    let n = matrix.len();
    let mid = n / 2;

    let mut a11 = zero_matrix(mid);
    let mut a12 = zero_matrix(mid);
    let mut a21 = zero_matrix(mid);
    let mut a22 = zero_matrix(mid);

    for i in 0..mid {
        for j in 0..mid {
            a11[i][j] = matrix[i][j];
            a12[i][j] = matrix[i][j + mid];
            a21[i][j] = matrix[i + mid][j];
            a22[i][j] = matrix[i + mid][j + mid];
        }
    }

    (a11, a12, a21, a22)
}

fn combine_matrices(c11: &Matrix, c12: &Matrix, c21: &Matrix, c22: &Matrix) -> Matrix {
    let mid = c11.len();
    let n = mid * 2;
    let mut result = zero_matrix(n);

    for i in 0..mid {
        for j in 0..mid {
            result[i][j] = c11[i][j];
            result[i][j + mid] = c12[i][j];
            result[i + mid][j] = c21[i][j];
            result[i + mid][j + mid] = c22[i][j];
        }
    }

    result
}

pub fn divide_and_conquer_sequential(a: &Matrix, b: &Matrix, threshold: usize) -> Matrix {
    let n = a.len();

    if n <= threshold {
        return iterative_multiply(a, b);
    }

    let (a11, a12, a21, a22) = split_matrix(a);
    let (b11, b12, b21, b22) = split_matrix(b);

    let c11 = matrix_add(
        &divide_and_conquer_sequential(&a11, &b11, threshold),
        &divide_and_conquer_sequential(&a12, &b21, threshold),
    );

    let c12 = matrix_add(
        &divide_and_conquer_sequential(&a11, &b12, threshold),
        &divide_and_conquer_sequential(&a12, &b22, threshold),
    );

    let c21 = matrix_add(
        &divide_and_conquer_sequential(&a21, &b11, threshold),
        &divide_and_conquer_sequential(&a22, &b21, threshold),
    );

    let c22 = matrix_add(
        &divide_and_conquer_sequential(&a21, &b12, threshold),
        &divide_and_conquer_sequential(&a22, &b22, threshold),
    );

    combine_matrices(&c11, &c12, &c21, &c22)
}

pub fn divide_and_conquer_parallel(a: &Matrix, b: &Matrix, threshold: usize, depth: usize, max_parallel_depth: usize) -> Matrix {
    let n = a.len();

    if n <= threshold {
        return iterative_multiply(a, b);
    }

    let (a11, a12, a21, a22) = split_matrix(a);
    let (b11, b12, b21, b22) = split_matrix(b);

    if depth < max_parallel_depth {
        let (((r1, r2), (r3, r4)), ((r5, r6), (r7, r8))) = rayon::join(
            || {
                rayon::join(
                    || rayon::join(
                        || divide_and_conquer_sequential(&a11, &b11, threshold),
                        || divide_and_conquer_sequential(&a12, &b21, threshold),
                    ),
                    || rayon::join(
                        || divide_and_conquer_sequential(&a11, &b12, threshold),
                        || divide_and_conquer_sequential(&a12, &b22, threshold),
                    ),
                )
            },
            || {
                rayon::join(
                    || rayon::join(
                        || divide_and_conquer_sequential(&a21, &b11, threshold),
                        || divide_and_conquer_sequential(&a22, &b21, threshold),
                    ),
                    || rayon::join(
                        || divide_and_conquer_sequential(&a21, &b12, threshold),
                        || divide_and_conquer_sequential(&a22, &b22, threshold),
                    ),
                )
            },
        );

        let c11 = matrix_add(&r1, &r2);
        let c12 = matrix_add(&r3, &r4);
        let c21 = matrix_add(&r5, &r6);
        let c22 = matrix_add(&r7, &r8);

        combine_matrices(&c11, &c12, &c21, &c22)
    } else {
        divide_and_conquer_sequential(a, b, threshold)
    }
}

pub fn strassen_sequential(a: &Matrix, b: &Matrix, threshold: usize) -> Matrix {
    let n = a.len();

    if n <= threshold {
        return iterative_multiply(a, b);
    }

    let (a11, a12, a21, a22) = split_matrix(a);
    let (b11, b12, b21, b22) = split_matrix(b);

    let m1 = strassen_sequential(&matrix_add(&a11, &a22), &matrix_add(&b11, &b22), threshold);
    let m2 = strassen_sequential(&matrix_add(&a21, &a22), &b11, threshold);
    let m3 = strassen_sequential(&a11, &matrix_sub(&b12, &b22), threshold);
    let m4 = strassen_sequential(&a22, &matrix_sub(&b21, &b11), threshold);
    let m5 = strassen_sequential(&matrix_add(&a11, &a12), &b22, threshold);
    let m6 = strassen_sequential(&matrix_sub(&a21, &a11), &matrix_add(&b11, &b12), threshold);
    let m7 = strassen_sequential(&matrix_sub(&a12, &a22), &matrix_add(&b21, &b22), threshold);

    let c11 = matrix_add(&matrix_sub(&matrix_add(&m1, &m4), &m5), &m7);
    let c12 = matrix_add(&m3, &m5);
    let c21 = matrix_add(&m2, &m4);
    let c22 = matrix_add(&matrix_add(&matrix_sub(&m1, &m2), &m3), &m6);

    combine_matrices(&c11, &c12, &c21, &c22)
}

pub fn strassen_parallel(a: &Matrix, b: &Matrix, threshold: usize, depth: usize, max_parallel_depth: usize) -> Matrix {
    let n = a.len();

    if n <= threshold {
        return iterative_multiply(a, b);
    }

    let (a11, a12, a21, a22) = split_matrix(a);
    let (b11, b12, b21, b22) = split_matrix(b);

    let s1_a = matrix_add(&a11, &a22);
    let s1_b = matrix_add(&b11, &b22);
    let s2_a = matrix_add(&a21, &a22);
    let s3_b = matrix_sub(&b12, &b22);
    let s4_b = matrix_sub(&b21, &b11);
    let s5_a = matrix_add(&a11, &a12);
    let s6_a = matrix_sub(&a21, &a11);
    let s6_b = matrix_add(&b11, &b12);
    let s7_a = matrix_sub(&a12, &a22);
    let s7_b = matrix_add(&b21, &b22);

    if depth < max_parallel_depth {
        let ((((m1, m2), (m3, m4)), ((m5, m6), m7)), _) = rayon::join(
            || {
                rayon::join(
                    || rayon::join(
                        || rayon::join(
                            || strassen_sequential(&s1_a, &s1_b, threshold),
                            || strassen_sequential(&s2_a, &b11, threshold),
                        ),
                        || rayon::join(
                            || strassen_sequential(&a11, &s3_b, threshold),
                            || strassen_sequential(&a22, &s4_b, threshold),
                        ),
                    ),
                    || rayon::join(
                        || rayon::join(
                            || strassen_sequential(&s5_a, &b22, threshold),
                            || strassen_sequential(&s6_a, &s6_b, threshold),
                        ),
                        || strassen_sequential(&s7_a, &s7_b, threshold),
                    ),
                )
            },
            || (),
        );

        let c11 = matrix_add(&matrix_sub(&matrix_add(&m1, &m4), &m5), &m7);
        let c12 = matrix_add(&m3, &m5);
        let c21 = matrix_add(&m2, &m4);
        let c22 = matrix_add(&matrix_add(&matrix_sub(&m1, &m2), &m3), &m6);

        combine_matrices(&c11, &c12, &c21, &c22)
    } else {
        strassen_sequential(a, b, threshold)
    }
}

pub fn dc_sequential_with_padding(a: &Matrix, b: &Matrix) -> Matrix {
    let original_size = a.len();
    let a_padded = pad_to_power_of_2(a);
    let b_padded = pad_to_power_of_2(b);
    let result = divide_and_conquer_sequential(&a_padded, &b_padded, 64);
    unpad_matrix(&result, original_size)
}

pub fn dc_parallel_with_padding(a: &Matrix, b: &Matrix) -> Matrix {
    let original_size = a.len();
    let a_padded = pad_to_power_of_2(a);
    let b_padded = pad_to_power_of_2(b);
    let result = divide_and_conquer_parallel(&a_padded, &b_padded, 64, 0, 2);
    unpad_matrix(&result, original_size)
}

pub fn strassen_sequential_with_padding(a: &Matrix, b: &Matrix) -> Matrix {
    let original_size = a.len();
    let a_padded = pad_to_power_of_2(a);
    let b_padded = pad_to_power_of_2(b);
    let result = strassen_sequential(&a_padded, &b_padded, 64);
    unpad_matrix(&result, original_size)
}

pub fn strassen_parallel_with_padding(a: &Matrix, b: &Matrix) -> Matrix {
    let original_size = a.len();
    let a_padded = pad_to_power_of_2(a);
    let b_padded = pad_to_power_of_2(b);
    let result = strassen_parallel(&a_padded, &b_padded, 64, 0, 2);
    unpad_matrix(&result, original_size)
}

fn get_memory_usage_mb() -> f64 {
    let mut sys = System::new_all();
    sys.refresh_all();

    let pid = sysinfo::get_current_pid().expect("Failed to get PID");
    if let Some(process) = sys.process(pid) {
        return process.memory() as f64 / (1024.0 * 1024.0);
    }
    0.0
}

fn matrices_approx_equal(a: &Matrix, b: &Matrix, tolerance: f64) -> (bool, f64) {
    let n = a.len();
    let mut max_diff = 0.0f64;

    for i in 0..n {
        for j in 0..n {
            let diff = (a[i][j] - b[i][j]).abs();
            max_diff = max_diff.max(diff);
        }
    }

    (max_diff < tolerance, max_diff)
}

#[derive(Debug)]
struct BenchmarkResult {
    name: String,
    mean_time: f64,
    min_time: f64,
    max_time: f64,
    memory_used_mb: f64,
    correct: Option<bool>,
}

fn benchmark_algorithm<F>(name: &str, algorithm: F, a: &Matrix, b: &Matrix, runs: usize) -> (BenchmarkResult, Matrix)
where
    F: Fn(&Matrix, &Matrix) -> Matrix,
{
    let mut times = Vec::with_capacity(runs);
    let memory_before = get_memory_usage_mb();
    let mut result = zero_matrix(1);

    for _ in 0..runs {
        let start = Instant::now();
        result = algorithm(a, b);
        let elapsed = start.elapsed().as_secs_f64();
        times.push(elapsed);
    }

    let memory_after = get_memory_usage_mb();
    let mean_time = times.iter().sum::<f64>() / times.len() as f64;
    let min_time = times.iter().cloned().fold(f64::INFINITY, f64::min);
    let max_time = times.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

    (
        BenchmarkResult {
            name: name.to_string(),
            mean_time,
            min_time,
            max_time,
            memory_used_mb: (memory_after - memory_before).max(0.0),
            correct: None,
        },
        result,
    )
}

fn run_benchmark(sizes: &[usize]) -> Vec<(usize, Vec<BenchmarkResult>)> {
    let mut all_results = Vec::new();

    println!("{}", "=".repeat(70));
    println!("Matrix Multiplication Benchmark - Rust Implementation");
    println!("{}", "=".repeat(70));
    println!("CPU cores available: {}", rayon::current_num_threads());
    println!();

    for &n in sizes {
        println!("\n{}", "=".repeat(70));
        println!("Matrix size: {}x{}", n, n);
        println!("{}", "=".repeat(70));

        let a = generate_seeded_matrix(n, 42);
        let b = generate_seeded_matrix(n, 43);

        let mut results = Vec::new();
        let mut reference_result: Option<Matrix> = None;

        if n <= 256 {
            print!("Running Iterative... ");
            std::io::stdout().flush().unwrap();
            let (mut bench, result) = benchmark_algorithm("Iterative", iterative_multiply, &a, &b, 1);
            println!("Done: {:.4}s", bench.mean_time);
            reference_result = Some(result);
            bench.correct = Some(true);
            results.push(bench);
        } else {
            println!("Skipping Iterative (too slow for this size)");
        }

        print!("Running D&C Sequential... ");
        std::io::stdout().flush().unwrap();
        let (mut bench, result) = benchmark_algorithm("D&C Sequential", dc_sequential_with_padding, &a, &b, 3);
        println!("Done: {:.4}s", bench.mean_time);
        if let Some(ref reference) = reference_result {
            let (correct, _) = matrices_approx_equal(reference, &result, 1e-5);
            bench.correct = Some(correct);
        } else {
            reference_result = Some(result);
            bench.correct = Some(true);
        }
        results.push(bench);

        print!("Running D&C Parallel... ");
        std::io::stdout().flush().unwrap();
        let (mut bench, result) = benchmark_algorithm("D&C Parallel", dc_parallel_with_padding, &a, &b, 3);
        println!("Done: {:.4}s", bench.mean_time);
        if let Some(ref reference) = reference_result {
            let (correct, _) = matrices_approx_equal(reference, &result, 1e-5);
            bench.correct = Some(correct);
        }
        results.push(bench);

        print!("Running Strassen Sequential... ");
        std::io::stdout().flush().unwrap();
        let (mut bench, result) = benchmark_algorithm("Strassen Sequential", strassen_sequential_with_padding, &a, &b, 3);
        println!("Done: {:.4}s", bench.mean_time);
        if let Some(ref reference) = reference_result {
            let (correct, _) = matrices_approx_equal(reference, &result, 1e-5);
            bench.correct = Some(correct);
        }
        results.push(bench);

        print!("Running Strassen Parallel... ");
        std::io::stdout().flush().unwrap();
        let (mut bench, result) = benchmark_algorithm("Strassen Parallel", strassen_parallel_with_padding, &a, &b, 3);
        println!("Done: {:.4}s", bench.mean_time);
        if let Some(ref reference) = reference_result {
            let (correct, _) = matrices_approx_equal(reference, &result, 1e-5);
            bench.correct = Some(correct);
        }
        results.push(bench);

        println!("\nResults:");
        println!("{}", "-".repeat(70));
        println!(
            "{:<25} {:<12} {:<12} {:<10}",
            "Algorithm", "Time (s)", "Memory (MB)", "Correct"
        );
        println!("{}", "-".repeat(70));

        for r in &results {
            let correct_str = match r.correct {
                Some(true) => "Yes",
                Some(false) => "No",
                None => "N/A",
            };
            println!(
                "{:<25} {:<12.4} {:<12.2} {:<10}",
                r.name, r.mean_time, r.memory_used_mb, correct_str
            );
        }

        all_results.push((n, results));
    }

    all_results
}

fn save_results(results: &[(usize, Vec<BenchmarkResult>)], filename: &str) {
    let mut file = File::create(filename).expect("Failed to create results file");

    writeln!(file, "{{").unwrap();
    for (i, (size, benchmarks)) in results.iter().enumerate() {
        writeln!(file, "  \"{}\": [", size).unwrap();
        for (j, bench) in benchmarks.iter().enumerate() {
            let correct_str = match bench.correct {
                Some(true) => "true",
                Some(false) => "false",
                None => "null",
            };
            writeln!(
                file,
                "    {{\"name\": \"{}\", \"mean_time\": {:.6}, \"min_time\": {:.6}, \"max_time\": {:.6}, \"memory_used_mb\": {:.2}, \"correct\": {}}}{}",
                bench.name,
                bench.mean_time,
                bench.min_time,
                bench.max_time,
                bench.memory_used_mb,
                correct_str,
                if j < benchmarks.len() - 1 { "," } else { "" }
            ).unwrap();
        }
        writeln!(
            file,
            "  ]{}",
            if i < results.len() - 1 { "," } else { "" }
        )
        .unwrap();
    }
    writeln!(file, "}}").unwrap();

    println!("\nResults saved to {}", filename);
}

fn main() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(num_cpus::get())
        .build_global()
        .unwrap_or_else(|_| {});

    let sizes = vec![64, 128, 256, 512];
    let results = run_benchmark(&sizes);

    save_results(&results, "benchmark_results_rust.json");

    println!("\n{}", "=".repeat(70));
    println!("Benchmark complete!");
    println!("{}", "=".repeat(70));
}
