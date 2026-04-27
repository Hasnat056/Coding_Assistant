import csv
import glob
import os

from DynamicAnalyzer import DynamicAnalyzer
from StaticAnalyzer import StaticAnalyzer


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
    def run_batch(cls, n, folder="project-codenet-c++", output_file="features.csv"):
        """
        Run the extractor on up to n .cpp files from folder (sorted by name)
        and write one CSV row per file to output_file.

        Files that raise any exception (compile error, parse error, etc.) are
        skipped with a warning — the batch continues.

        Args:
            n:           Number of files to process.
            folder:      Path to the C++ source folder, absolute or relative to
                         this script's directory.
            output_file: Output CSV path, absolute or relative to this script's
                         directory.
        """
        base_dir = os.path.dirname(os.path.abspath(__file__))

        folder_path = folder if os.path.isabs(folder) else os.path.join(base_dir, folder)
        output_path = output_file if os.path.isabs(output_file) else os.path.join(base_dir, output_file)

        cpp_files = sorted(glob.glob(os.path.join(folder_path, "*.cpp")))
        if not cpp_files:
            print(f"No .cpp files found in {folder_path}")
            return

        files_to_process = cpp_files[:n]
        total = len(files_to_process)
        print(f"Processing {total} / {len(cpp_files)} files from {folder_path}")

        rows = []
        for i, fp in enumerate(files_to_process, 1):
            label = os.path.basename(fp)
            print(f"  [{i:>{len(str(total))}}/{total}] {label}", end="  ", flush=True)
            try:
                features = cls(fp).extract()
                features["file"] = label
                rows.append(features)
                print("OK")
            except Exception as e:
                print(f"FAILED — {e}")

        if not rows:
            print("No results to write.")
            return

        # Build a stable column order: file first, then all feature keys from the
        # first successful row (every row should have the same keys by design).
        fieldnames = ["file"] + [k for k in rows[0] if k != "file"]

        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames,
                                    extrasaction="ignore", restval="")
            writer.writeheader()
            writer.writerows(rows)

        print(f"\nWrote {len(rows)} rows → {output_path}")


if __name__ == "__main__":
    # Single-file usage
    # Extractor("test4.cpp").run_analyzer()

    # Batch usage: process first 100 files, write to features.csv
    Extractor.run_batch(n=100)
