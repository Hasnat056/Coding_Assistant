import subprocess
import time
import resource
import os
import tempfile
import re
from collections import defaultdict


SYNTHETIC_STDIN = ("1\n" * 10).encode()


class DynamicAnalyzer:
    def __init__(self, cpp_file_path, timeout=5):
        self.cpp_file_path = cpp_file_path
        self.timeout = timeout

    # --------------------------------------------------
    # D1, D2, D3, D4, D11, D12 (CPU / execution)
    # --------------------------------------------------
    def _run_cpu_analysis(self):
        start_wall = time.perf_counter()
        usage_before = resource.getrusage(resource.RUSAGE_CHILDREN)

        try:
            run_proc = subprocess.run(
                [self.binary],
                input=SYNTHETIC_STDIN,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=self.timeout
            )
            runtime_error = run_proc.returncode != 0
        except subprocess.TimeoutExpired:
            return {
                "compilation_success": True,
                "execution_time_total": 0,
                "cpu_time_user": 0,
                "cpu_time_system": 0,
                "cpu_utilization_percent": 0,
                "runtime_error": 1,
            }

        usage_after = resource.getrusage(resource.RUSAGE_CHILDREN)
        end_wall = time.perf_counter()

        execution_time = end_wall - start_wall
        cpu_user = usage_after.ru_utime - usage_before.ru_utime
        cpu_system = usage_after.ru_stime - usage_before.ru_stime

        cpu_util = (
            (cpu_user + cpu_system) / execution_time * 100
            if execution_time > 0 else 0
        )

        return {
            "compilation_success": True,          # D11
            "execution_time_total": execution_time,  # D1
            "cpu_time_user": cpu_user,             # D2
            "cpu_time_system": cpu_system,         # D3
            "cpu_utilization_percent": cpu_util,   # D4
            "runtime_error": int(runtime_error)    # partial D12
        }

    # --------------------------------------------------
    # D5, D8, D12 (Memcheck summary)
    # --------------------------------------------------
    def _run_memcheck_summary(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log = os.path.join(tmpdir, "valgrind.log")

            cmd = [
                "valgrind", "--tool=memcheck",
                "--leak-check=full",
                "--track-origins=yes",
                f"--log-file={log}",
                self.binary
            ]

            subprocess.run(cmd, input=SYNTHETIC_STDIN,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           timeout=self.timeout * 10)

            with open(log) as f:
                report = f.read()

            allocs = re.search(r"total heap usage:\s+(\d+)\s+allocs", report)
            leaks = re.search(r"definitely lost:\s+(\d+)", report)

            runtime_errors = len(
                re.findall(r"Invalid read|Invalid write|Use of uninitialised", report)
            )

            return {
                "memory_allocation_count": int(allocs.group(1)) if allocs else 0,  # D7
                "memory_leak_detected": 1 if (leaks and int(leaks.group(1)) > 0) else 0,     # D8
                "runtime_error_count": runtime_errors                               # part D12
            }

    # --------------------------------------------------
    # D5 (peak heap via trace-malloc)
    # --------------------------------------------------
    def _run_memcheck_peak_heap(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log = os.path.join(tmpdir, "valgrind.log")

            cmd = [
                "valgrind", "--tool=memcheck",
                "--trace-malloc=yes",
                f"--log-file={log}",
                self.binary
            ]

            subprocess.run(cmd, input=SYNTHETIC_STDIN,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           timeout=self.timeout * 10)

            current = 0
            peak = 0
            alloc_map = {}

            with open(log) as f:
                for line in f:
                    m = re.search(r"malloc\((\d+)\)\s*=\s*(0x[0-9a-fA-F]+)", line)
                    if m:
                        size, ptr = int(m.group(1)), m.group(2)
                        alloc_map[ptr] = size
                        current += size
                        peak = max(peak, current)
                        continue

                    m = re.search(r"free\((0x[0-9a-fA-F]+)\)", line)
                    if m:
                        size = alloc_map.pop(m.group(1), 0)
                        current -= size

            return {"memory_usage_peak": peak}  # D5

    # --------------------------------------------------
    # D9, D10 (Callgrind)
    # --------------------------------------------------
    def _run_callgrind(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = os.path.join(tmpdir, "callgrind.out")

            subprocess.run(
                ["valgrind", "--tool=callgrind",
                 f"--callgrind-out-file={out}", self.binary],
                input=SYNTHETIC_STDIN,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                timeout=self.timeout * 20
            )

            graph = defaultdict(list)
            total_calls = 0
            current_fn = None

            with open(out) as fh:
                for line in fh:
                    line = line.strip()
                    if line.startswith("fn="):
                        current_fn = line[3:]
                    elif line.startswith("cfn=") and current_fn:
                        graph[current_fn].append(line[4:])
                    elif line.startswith("calls="):
                        parts = line.split("=")[1].split()
                        total_calls += int(parts[0])

            def dfs(f, stack):
                if f in stack:
                    return 1
                stack.add(f)
                depth = 1
                for c in graph.get(f, []):
                    depth = max(depth, 1 + dfs(c, stack))
                stack.remove(f)
                return depth

            max_depth = max((dfs(f, set()) for f in graph), default=1)

            return {
                "function_calls_total": total_calls,      # D10
                "function_call_max_depth": max_depth      # D9
            }

    def _compile(self):
        tmpdir = tempfile.TemporaryDirectory()
        self._tmpdir = tmpdir
        self.binary = os.path.join(tmpdir.name, "program")

        compile_cmd = ["g++", self.cpp_file_path, "-O0", "-g", "-o", self.binary]

        proc = subprocess.run(
            compile_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )

        return proc.returncode == 0

    # --------------------------------------------------
    # Public API
    # --------------------------------------------------
    def analyze(self):
        if not self._compile():
            return {
                "D1_execution_time_total": 0,
                "D2_cpu_time_user": 0,
                "D3_cpu_time_system": 0,
                "D4_cpu_utilization_percent": 0,

                "D5_memory_usage_peak": 0,
                "D6_memory_usage_avg": 0,
                "D7_memory_allocation_count": 0,
                "D8_memory_leak_detected": 0,

                "D9_function_call_max_depth": 0,
                "D10_function_calls_total": 0,

                "D11_compilation_success": False,
                "D12_runtime_error_count": 0,
            }

        empty_cpu = {
            "compilation_success": True,
            "execution_time_total": 0,
            "cpu_time_user": 0,
            "cpu_time_system": 0,
            "cpu_utilization_percent": 0,
            "runtime_error": 1,
        }
        empty_mem = {"memory_allocation_count": 0, "memory_leak_detected": 0, "runtime_error_count": 0}
        empty_peak = {"memory_usage_peak": 0}
        empty_calls = {"function_calls_total": 0, "function_call_max_depth": 0}

        try:
            try:
                cpu = self._run_cpu_analysis()
            except subprocess.TimeoutExpired:
                cpu = empty_cpu
            try:
                mem = self._run_memcheck_summary()
            except subprocess.TimeoutExpired:
                mem = empty_mem
            try:
                peak = self._run_memcheck_peak_heap()
            except subprocess.TimeoutExpired:
                peak = empty_peak
            try:
                calls = self._run_callgrind()
            except subprocess.TimeoutExpired:
                calls = empty_calls
        finally:
            self._tmpdir.cleanup()

        return {
            # D1–D4
            "D1_execution_time_total": cpu.get("execution_time_total"),
            "D2_cpu_time_user": cpu.get("cpu_time_user"),
            "D3_cpu_time_system": cpu.get("cpu_time_system"),
            "D4_cpu_utilization_percent": cpu.get("cpu_utilization_percent"),

            # D5–D8
            "D5_memory_usage_peak": peak.get("memory_usage_peak"),
            "D6_memory_usage_avg": None,   # D6 intentionally omitted
            "D7_memory_allocation_count": mem.get("memory_allocation_count"),
            "D8_memory_leak_detected": mem.get("memory_leak_detected"),

            # D9–D10
            "D9_function_call_max_depth": calls.get("function_call_max_depth"),
            "D10_function_calls_total": calls.get("function_calls_total"),

            # D11–D12
            "D11_compilation_success": cpu.get("compilation_success"),
            "D12_runtime_error_count": (
                cpu.get("runtime_error", 0) +
                mem.get("runtime_error_count", 0)
            )
        }


if __name__ == '__main__':
    ana = DynamicAnalyzer('test4.cpp')
    print(ana.analyze())