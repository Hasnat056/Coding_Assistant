import csv
import glob
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

from DynamicAnalyzer import DynamicAnalyzer
from StaticAnalyzer import StaticAnalyzer


def _extract_one(args):
    """Worker: extract features for a single file. Module-level for picklability."""
    idx, fp = args
    label = os.path.basename(fp)
    try:
        features = Extractor(fp).extract()
        features["file"] = label
        return idx, label, features, None
    except Exception as e:
        return idx, label, None, str(e)


class Extractor:
    def __init__(self, file_path):
        self.file_path = file_path
        self.dynamic_analyzer = DynamicAnalyzer(file_path)
        self.static_analyzer = StaticAnalyzer(file_path)

    def extract(self):
        """Run both analyzers and return a merged feature dict."""
        static_results = self.static_analyzer.analyze()
        dynamic_results = self.dynamic_analyzer.analyze()
        return {**static_results, **dynamic_results}

    def run_analyzer(self):
        results = self.extract()
        print(f'File : {self.file_path}')
        print('Analyzer Results:')
        for key, value in results.items():
            print(f'{key}: {value}')

    @classmethod
    def run_batch(cls, n, folder="testfiles", output_file="features.csv",
                  offset=0, append=False, workers=1):
        """
        Run the extractor on up to n .cpp files from folder (sorted by name),
        starting at index `offset`, and write one CSV row per file to output_file.

        Files that raise any exception (compile error, parse error, etc.) are
        skipped with a warning — the batch continues.

        Args:
            n:           Number of files to process.
            folder:      Path to the C++ source folder, absolute or relative to
                         this script's directory.
            output_file: Output CSV path, absolute or relative to this script's
                         directory.
            offset:      Index of the first file to process (0-based, after sort).
            append:      If True, append rows to an existing output_file instead
                         of overwriting it. The header is only written if the
                         file does not already exist.
            workers:     Number of parallel processes. 1 (default) runs serially.
                         Row order in the output CSV always matches sorted input
                         order, regardless of worker count.
        """
        base_dir = os.path.dirname(os.path.abspath(__file__))

        folder_path = folder if os.path.isabs(folder) else os.path.join(base_dir, folder)
        output_path = output_file if os.path.isabs(output_file) else os.path.join(base_dir, output_file)

        cpp_files = sorted(glob.glob(os.path.join(folder_path, "*.cpp")))
        if not cpp_files:
            print(f"No .cpp files found in {folder_path}")
            return

        files_to_process = cpp_files[offset:offset + n]
        total = len(files_to_process)
        if total == 0:
            print(f"No files to process at offset={offset} (only {len(cpp_files)} files in {folder_path})")
            return
        print(f"Processing {total} files [offset={offset}..{offset + total - 1}] "
              f"of {len(cpp_files)} from {folder_path} "
              f"(workers={workers})")

        results = [None] * total  # indexed by position to preserve input order
        width = len(str(total))

        if workers <= 1:
            for i, fp in enumerate(files_to_process, 1):
                label = os.path.basename(fp)
                print(f"  [{i:>{width}}/{total}] {label}", end="  ", flush=True)
                try:
                    features = cls(fp).extract()
                    features["file"] = label
                    results[i - 1] = features
                    print("OK")
                except Exception as e:
                    print(f"FAILED — {e}")
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_extract_one, (i, fp))
                           for i, fp in enumerate(files_to_process)]
                done = 0
                for fut in as_completed(futures):
                    idx, label, features, err = fut.result()
                    done += 1
                    if err:
                        print(f"  [{done:>{width}}/{total}] {label}  FAILED — {err}")
                    else:
                        results[idx] = features
                        print(f"  [{done:>{width}}/{total}] {label}  OK")

        rows = [r for r in results if r is not None]

        if not rows:
            print("No results to write.")
            return

        # Build a stable column order: file first, then all feature keys from the
        # first successful row (every row should have the same keys by design).
        fieldnames = ["file"] + [k for k in rows[0] if k != "file"]

        file_exists = os.path.exists(output_path)
        mode = "a" if append and file_exists else "w"
        with open(output_path, mode, newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames,
                                    extrasaction="ignore", restval="")
            if mode == "w":
                writer.writeheader()
            writer.writerows(rows)

        verb = "Appended" if mode == "a" else "Wrote"
        print(f"\n{verb} {len(rows)} rows → {output_path}")


if __name__ == "__main__":
    # Single-file usage
    # Extractor("test4.cpp").run_analyzer()

    # Batch usage: process first 100 files, write to features.csv
    Extractor.run_batch(n=100)
