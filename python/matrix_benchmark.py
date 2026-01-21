#!/usr/bin/env python3

import random
import time
import psutil
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import cpu_count
import json
from typing import Tuple, List, Callable


def generate_random_matrix(n: int) -> List[List[float]]:
    return [[random.random() * 100 for _ in range(n)] for _ in range(n)]


def create_zero_matrix(n: int) -> List[List[float]]:
    return [[0.0 for _ in range(n)] for _ in range(n)]


def pad_matrix_to_power_of_2(matrix: List[List[float]]) -> List[List[float]]:
    n = len(matrix)
    m = 1
    while m < n:
        m *= 2
    if m == n:
        return matrix

    padded = [[0.0 for _ in range(m)] for _ in range(m)]
    for i in range(n):
        for j in range(n):
            padded[i][j] = matrix[i][j]
    return padded


def unpad_matrix(matrix: List[List[float]], original_size: int) -> List[List[float]]:
    return [row[:original_size] for row in matrix[:original_size]]


def iterative_multiply(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    n = len(A)
    C = create_zero_matrix(n)

    for i in range(n):
        for j in range(n):
            for k in range(n):
                C[i][j] += A[i][k] * B[k][j]

    return C


def matrix_add(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    n = len(A)
    return [[A[i][j] + B[i][j] for j in range(n)] for i in range(n)]


def matrix_subtract(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    n = len(A)
    return [[A[i][j] - B[i][j] for j in range(n)] for i in range(n)]


def divide_matrix(matrix: List[List[float]]) -> Tuple[List[List[float]], List[List[float]],
                                                        List[List[float]], List[List[float]]]:
    n = len(matrix)
    mid = n // 2

    m11 = [row[:mid] for row in matrix[:mid]]
    m12 = [row[mid:] for row in matrix[:mid]]
    m21 = [row[:mid] for row in matrix[mid:]]
    m22 = [row[mid:] for row in matrix[mid:]]

    return m11, m12, m21, m22


def combine_matrices(c11: List[List[float]], c12: List[List[float]],
                     c21: List[List[float]], c22: List[List[float]]) -> List[List[float]]:
    n = len(c11)
    result = [[0.0 for _ in range(2 * n)] for _ in range(2 * n)]

    for i in range(n):
        for j in range(n):
            result[i][j] = c11[i][j]
            result[i][j + n] = c12[i][j]
            result[i + n][j] = c21[i][j]
            result[i + n][j + n] = c22[i][j]

    return result


def simple_multiply(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    n = len(A)
    C = create_zero_matrix(n)

    for i in range(n):
        for k in range(n):
            for j in range(n):
                C[i][j] += A[i][k] * B[k][j]

    return C


def _dc_multiply_task(args):
    A, B = args
    return divide_and_conquer_sequential(A, B)


def divide_and_conquer_sequential(A: List[List[float]], B: List[List[float]],
                                   threshold: int = 64) -> List[List[float]]:
    n = len(A)

    if n <= threshold:
        return simple_multiply(A, B)

    A11, A12, A21, A22 = divide_matrix(A)
    B11, B12, B21, B22 = divide_matrix(B)

    C11_1 = divide_and_conquer_sequential(A11, B11, threshold)
    C11_2 = divide_and_conquer_sequential(A12, B21, threshold)
    C11 = matrix_add(C11_1, C11_2)

    C12_1 = divide_and_conquer_sequential(A11, B12, threshold)
    C12_2 = divide_and_conquer_sequential(A12, B22, threshold)
    C12 = matrix_add(C12_1, C12_2)

    C21_1 = divide_and_conquer_sequential(A21, B11, threshold)
    C21_2 = divide_and_conquer_sequential(A22, B21, threshold)
    C21 = matrix_add(C21_1, C21_2)

    C22_1 = divide_and_conquer_sequential(A21, B12, threshold)
    C22_2 = divide_and_conquer_sequential(A22, B22, threshold)
    C22 = matrix_add(C22_1, C22_2)

    return combine_matrices(C11, C12, C21, C22)


def divide_and_conquer_parallel(A: List[List[float]], B: List[List[float]],
                                 threshold: int = 64, depth: int = 0,
                                 max_parallel_depth: int = 2) -> List[List[float]]:
    n = len(A)

    if n <= threshold:
        return simple_multiply(A, B)

    A11, A12, A21, A22 = divide_matrix(A)
    B11, B12, B21, B22 = divide_matrix(B)

    if depth < max_parallel_depth:
        with ProcessPoolExecutor(max_workers=min(8, cpu_count())) as executor:
            tasks = [
                (A11, B11), (A12, B21),
                (A11, B12), (A12, B22),
                (A21, B11), (A22, B21),
                (A21, B12), (A22, B22),
            ]
            results = list(executor.map(_dc_multiply_task, tasks))

        C11 = matrix_add(results[0], results[1])
        C12 = matrix_add(results[2], results[3])
        C21 = matrix_add(results[4], results[5])
        C22 = matrix_add(results[6], results[7])
    else:
        C11_1 = divide_and_conquer_sequential(A11, B11, threshold)
        C11_2 = divide_and_conquer_sequential(A12, B21, threshold)
        C11 = matrix_add(C11_1, C11_2)

        C12_1 = divide_and_conquer_sequential(A11, B12, threshold)
        C12_2 = divide_and_conquer_sequential(A12, B22, threshold)
        C12 = matrix_add(C12_1, C12_2)

        C21_1 = divide_and_conquer_sequential(A21, B11, threshold)
        C21_2 = divide_and_conquer_sequential(A22, B21, threshold)
        C21 = matrix_add(C21_1, C21_2)

        C22_1 = divide_and_conquer_sequential(A21, B12, threshold)
        C22_2 = divide_and_conquer_sequential(A22, B22, threshold)
        C22 = matrix_add(C22_1, C22_2)

    return combine_matrices(C11, C12, C21, C22)


def _strassen_task(args):
    A, B, threshold = args
    return strassen_sequential(A, B, threshold)


def strassen_sequential(A: List[List[float]], B: List[List[float]],
                        threshold: int = 64) -> List[List[float]]:
    n = len(A)

    if n <= threshold:
        return simple_multiply(A, B)

    A11, A12, A21, A22 = divide_matrix(A)
    B11, B12, B21, B22 = divide_matrix(B)

    M1 = strassen_sequential(matrix_add(A11, A22), matrix_add(B11, B22), threshold)
    M2 = strassen_sequential(matrix_add(A21, A22), B11, threshold)
    M3 = strassen_sequential(A11, matrix_subtract(B12, B22), threshold)
    M4 = strassen_sequential(A22, matrix_subtract(B21, B11), threshold)
    M5 = strassen_sequential(matrix_add(A11, A12), B22, threshold)
    M6 = strassen_sequential(matrix_subtract(A21, A11), matrix_add(B11, B12), threshold)
    M7 = strassen_sequential(matrix_subtract(A12, A22), matrix_add(B21, B22), threshold)

    C11 = matrix_add(matrix_subtract(matrix_add(M1, M4), M5), M7)
    C12 = matrix_add(M3, M5)
    C21 = matrix_add(M2, M4)
    C22 = matrix_add(matrix_subtract(matrix_add(M1, M3), M2), M6)

    return combine_matrices(C11, C12, C21, C22)


def strassen_parallel(A: List[List[float]], B: List[List[float]],
                      threshold: int = 64, depth: int = 0,
                      max_parallel_depth: int = 2) -> List[List[float]]:
    n = len(A)

    if n <= threshold:
        return simple_multiply(A, B)

    A11, A12, A21, A22 = divide_matrix(A)
    B11, B12, B21, B22 = divide_matrix(B)

    S1_A, S1_B = matrix_add(A11, A22), matrix_add(B11, B22)
    S2_A, S2_B = matrix_add(A21, A22), B11
    S3_A, S3_B = A11, matrix_subtract(B12, B22)
    S4_A, S4_B = A22, matrix_subtract(B21, B11)
    S5_A, S5_B = matrix_add(A11, A12), B22
    S6_A, S6_B = matrix_subtract(A21, A11), matrix_add(B11, B12)
    S7_A, S7_B = matrix_subtract(A12, A22), matrix_add(B21, B22)

    if depth < max_parallel_depth:
        with ProcessPoolExecutor(max_workers=min(7, cpu_count())) as executor:
            tasks = [
                (S1_A, S1_B, threshold),
                (S2_A, S2_B, threshold),
                (S3_A, S3_B, threshold),
                (S4_A, S4_B, threshold),
                (S5_A, S5_B, threshold),
                (S6_A, S6_B, threshold),
                (S7_A, S7_B, threshold),
            ]
            M = list(executor.map(_strassen_task, tasks))
        M1, M2, M3, M4, M5, M6, M7 = M
    else:
        M1 = strassen_sequential(S1_A, S1_B, threshold)
        M2 = strassen_sequential(S2_A, S2_B, threshold)
        M3 = strassen_sequential(S3_A, S3_B, threshold)
        M4 = strassen_sequential(S4_A, S4_B, threshold)
        M5 = strassen_sequential(S5_A, S5_B, threshold)
        M6 = strassen_sequential(S6_A, S6_B, threshold)
        M7 = strassen_sequential(S7_A, S7_B, threshold)

    C11 = matrix_add(matrix_subtract(matrix_add(M1, M4), M5), M7)
    C12 = matrix_add(M3, M5)
    C21 = matrix_add(M2, M4)
    C22 = matrix_add(matrix_subtract(matrix_add(M1, M3), M2), M6)

    return combine_matrices(C11, C12, C21, C22)


def multiply_with_padding(A: List[List[float]], B: List[List[float]],
                          algorithm: Callable) -> List[List[float]]:
    original_size = len(A)
    A_padded = pad_matrix_to_power_of_2(A)
    B_padded = pad_matrix_to_power_of_2(B)
    C_padded = algorithm(A_padded, B_padded)
    return unpad_matrix(C_padded, original_size)


def get_memory_usage() -> float:
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)


def mean(values: List[float]) -> float:
    return sum(values) / len(values)


def std_dev(values: List[float]) -> float:
    m = mean(values)
    variance = sum((x - m) ** 2 for x in values) / len(values)
    return variance ** 0.5


def matrices_are_close(A: List[List[float]], B: List[List[float]],
                       rtol: float = 1e-5, atol: float = 1e-8) -> bool:
    if len(A) != len(B) or len(A[0]) != len(B[0]):
        return False

    for i in range(len(A)):
        for j in range(len(A[0])):
            if abs(A[i][j] - B[i][j]) > atol + rtol * abs(B[i][j]):
                return False
    return True


def max_difference(A: List[List[float]], B: List[List[float]]) -> float:
    max_diff = 0.0
    for i in range(len(A)):
        for j in range(len(A[0])):
            max_diff = max(max_diff, abs(A[i][j] - B[i][j]))
    return max_diff


def benchmark_algorithm(name: str, algorithm: Callable,
                       A: List[List[float]], B: List[List[float]],
                       needs_padding: bool = False,
                       runs: int = 3) -> dict:
    times = []
    memory_before = get_memory_usage()
    peak_memory = memory_before
    result = None

    for _ in range(runs):
        start = time.perf_counter()
        if needs_padding:
            result = multiply_with_padding(A, B, algorithm)
        else:
            result = algorithm(A, B)
        end = time.perf_counter()
        times.append(end - start)

        current_memory = get_memory_usage()
        peak_memory = max(peak_memory, current_memory)

    return {
        "name": name,
        "mean_time": mean(times),
        "min_time": min(times),
        "max_time": max(times),
        "std_time": std_dev(times),
        "memory_used_mb": peak_memory - memory_before,
        "peak_memory_mb": peak_memory,
        "result": result
    }


def verify_correctness(results: List[dict], reference_name: str = "Reference") -> bool:
    reference = None
    for r in results:
        if r["name"] == reference_name:
            reference = r["result"]
            break

    if reference is None:
        reference = results[0]["result"]

    all_correct = True
    for r in results:
        if r["result"] is not None:
            is_close = matrices_are_close(reference, r["result"], rtol=1e-5, atol=1e-8)
            r["correct"] = is_close
            if not is_close:
                all_correct = False
                r["max_error"] = max_difference(reference, r["result"])

    return all_correct


def run_benchmark(sizes: List[int] = None) -> dict:
    if sizes is None:
        sizes = [64, 128, 256, 512]

    all_results = {}

    print("=" * 70)
    print("Matrix Multiplication Benchmark - Python Implementation (Pure Python)")
    print("=" * 70)
    print(f"CPU cores available: {cpu_count()}")
    print()

    for n in sizes:
        print(f"\n{'='*70}")
        print(f"Matrix size: {n}x{n}")
        print("=" * 70)

        random.seed(42)
        A = generate_random_matrix(n)
        B = generate_random_matrix(n)

        results = []

        print("Running Reference (simple multiplication)...", end=" ", flush=True)
        ref_result = benchmark_algorithm("Reference", simple_multiply, A, B, runs=5)
        results.append(ref_result)
        print(f"Done: {ref_result['mean_time']:.4f}s")

        if n <= 256:
            print("Running Iterative...", end=" ", flush=True)
            iter_result = benchmark_algorithm("Iterative", iterative_multiply, A, B, runs=1)
            results.append(iter_result)
            print(f"Done: {iter_result['mean_time']:.4f}s")
        else:
            print("Skipping Iterative (too slow for this size)")
            results.append({"name": "Iterative", "mean_time": None, "correct": None, "result": None})

        print("Running Divide & Conquer (sequential)...", end=" ", flush=True)
        dc_seq_result = benchmark_algorithm(
            "D&C Sequential",
            divide_and_conquer_sequential,
            A, B, needs_padding=True, runs=3
        )
        results.append(dc_seq_result)
        print(f"Done: {dc_seq_result['mean_time']:.4f}s")

        print("Running Divide & Conquer (parallel)...", end=" ", flush=True)
        dc_par_result = benchmark_algorithm(
            "D&C Parallel",
            divide_and_conquer_parallel,
            A, B, needs_padding=True, runs=3
        )
        results.append(dc_par_result)
        print(f"Done: {dc_par_result['mean_time']:.4f}s")

        print("Running Strassen (sequential)...", end=" ", flush=True)
        strassen_seq_result = benchmark_algorithm(
            "Strassen Sequential",
            strassen_sequential,
            A, B, needs_padding=True, runs=3
        )
        results.append(strassen_seq_result)
        print(f"Done: {strassen_seq_result['mean_time']:.4f}s")

        print("Running Strassen (parallel)...", end=" ", flush=True)
        strassen_par_result = benchmark_algorithm(
            "Strassen Parallel",
            strassen_parallel,
            A, B, needs_padding=True, runs=3
        )
        results.append(strassen_par_result)
        print(f"Done: {strassen_par_result['mean_time']:.4f}s")

        verify_correctness(results)

        print("\nResults:")
        print("-" * 70)
        print(f"{'Algorithm':<25} {'Time (s)':<12} {'Memory (MB)':<12} {'Correct':<10}")
        print("-" * 70)

        for r in results:
            time_str = f"{r['mean_time']:.4f}" if r['mean_time'] else "N/A"
            mem_str = f"{r.get('memory_used_mb', 0):.2f}" if r.get('memory_used_mb') else "N/A"
            correct_str = "Yes" if r.get('correct', None) else ("No" if r.get('correct') == False else "N/A")
            print(f"{r['name']:<25} {time_str:<12} {mem_str:<12} {correct_str:<10}")

        all_results[n] = [
            {k: v for k, v in r.items() if k != 'result'}
            for r in results
        ]

    return all_results


def save_results(results: dict, filename: str = "benchmark_results_python.json"):
    with open(filename, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {filename}")


if __name__ == "__main__":
    results = run_benchmark(sizes=[64, 128, 256, 512])
    save_results(results)
    print("\n" + "=" * 70)
    print("Benchmark complete!")
    print("=" * 70)
