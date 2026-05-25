import time
import os
from pathlib import Path
import argparse
import torch
import numpy as np
from torch.profiler import profile, schedule, ProfilerActivity

from models.bert.setup_bert_objs import (
    load_bert_checkpoint, get_bert_test_loader
    )
from models.bilstm_crf.setup_bilstm_objs import (
    load_bilstmcrf_checkpoint, get_bilstmcrf_test_loader
    )
from resources.process_data import read_pickle_df
from resources.config import get_config, DEFAULT_DEVICE, RANDOM_SEED
from resources.evaluate import evaluate_model

from .bench_utils import (
    setup_benchmark_environment,
    save_test_results,
    plot_model_comparison
    )


class NERBenchmarker:
    """A benchmarker class to measure inference and training performance of NER models."""
    
    def __init__(self, model, dataloader, device, run_name, optimizer):
        """Initializes the benchmarker.

        Args:
            model (torch.nn.Module): The model to benchmark.
            dataloader (DataLoader): DataLoader providing the benchmark data.
            device (torch.device): Device to run the benchmark on.
            run_name (str): Identifier for the run ('bert' or 'bilstm_crf').
            optimizer (torch.optim.Optimizer): Optimizer used for the training benchmark.
        """
        self.model = model.to(device)
        self.dataloader = dataloader
        self.device = device
        self.run_name = run_name
        self.optimizer = optimizer

        self.prof_schedule = schedule(skip_first=1, wait=1, warmup=1, active=2, repeat=1)
        self.activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA] if device.type == "cuda" else [ProfilerActivity.CPU]

    def _get_tokens_in_batch(self, batch):
        """Extracts the token count for throughput calculations.

        Args:
            batch (dict): A batch of data from the dataloader.

        Returns:
            int: The total number of tokens in the batch.
        """
        if self.run_name == 'bert':
            inputs = batch['input_ids']
            return inputs.numel()

        else:
            inputs = batch['word_ids']
            max_seq = max(inputs, key=len)
            return len(max_seq) * len(inputs)

    def _extract_peak_memory(self, prof):
        """Helper to safely extract the true max memory footprint.

        Args:
            prof (torch.profiler.profile): The profiler instance after execution.

        Returns:
            float: Peak memory usage in Megabytes (MB).
        """
        if self.device.type == "cuda":
            return torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)

        prof_averages = prof.key_averages()
        peak_bytes = 0
        for evt in prof_averages:
            mem = getattr(evt, "self_cpu_memory_usage", getattr(evt, "cpu_memory_usage", 0))
            if mem > peak_bytes:
                peak_bytes = mem

        return max(0, peak_bytes / (1024 ** 2))

    def benchmark_inference(self):
        """Simulates inference and records performance metrics.

        Returns:
            tuple: A tuple containing:
                - avg_latency_ms (float): Average inference latency per batch in ms.
                - peak_mem_mb (float): Peak memory footprint in MB.
                - throughput (float): Processed tokens per second.
        """
        print(f"[{self.run_name}] Simulating Inference...")
        self.model.eval()

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        step_times = []
        total_tokens = 0

        # --- Phase 1: Clean Timing (No Profiler Overhead) ---
        with torch.no_grad():
            for step, batch in enumerate(self.dataloader):
                batch.pop('label_names', None)
                if self.run_name == 'bert':
                    batch = {k: v.to(self.device) for k, v in batch.items()}

                tokens_in_batch = self._get_tokens_in_batch(batch)

                start_time = time.perf_counter()
                _ = self.model(**batch)

                if self.device.type == 'cuda':
                    torch.cuda.synchronize()
                end_time = time.perf_counter()

                if step in [3, 4]:
                    step_times.append(end_time - start_time)
                    total_tokens += tokens_in_batch

                if step >= 4: break

        # --- Phase 2: Memory Profiling ---
        with torch.no_grad():
            with profile(
                activities=self.activities, schedule=self.prof_schedule,
                profile_memory=True, record_shapes=True
            ) as prof:
                for step, batch in enumerate(self.dataloader):
                    batch.pop('label_names', None)
                    if self.run_name == 'bert':
                        batch = {k: v.to(self.device) for k, v in batch.items()}

                    _ = self.model(**batch)

                    if self.device.type == 'cuda':
                        torch.cuda.synchronize()

                    prof.step()
                    if step >= 4: break

        avg_latency_ms = np.mean(step_times) * 1000
        throughput = total_tokens / np.sum(step_times) # Tokens per second
        peak_mem_mb = self._extract_peak_memory(prof)

        return avg_latency_ms, peak_mem_mb, throughput

    def benchmark_training(self):
        """Simulates a training step and records performance metrics.

        Returns:
            tuple: A tuple containing:
                - avg_batch_time_ms (float): Average training step latency per batch in ms.
                - peak_mem_mb (float): Peak memory footprint in MB.
                - throughput (float): Processed tokens per second during training.
                
        Raises:
            ValueError: If the optimizer is not provided.
        """
        print(f"[{self.run_name}] Simulating Training Step...")
        if not self.optimizer:
            raise ValueError('Optimizer is required for training benchmark.')

        self.model.train()

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        step_times = []
        total_tokens = 0

        # --- Phase 1: Clean Timing (No Profiler Overhead) ---
        for step, batch in enumerate(self.dataloader):
            batch.pop('label_names', None)

            if self.run_name == 'bert':
                batch = {k: v.to(self.device) for k, v in batch.items()}

            tokens_in_batch = self._get_tokens_in_batch(batch)

            start_time = time.perf_counter()

            outputs = self.model(**batch)
            loss = outputs.loss if self.run_name == 'bert' else outputs

            loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()

            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            end_time = time.perf_counter()

            if step in [3, 4]:
                step_times.append(end_time - start_time)
                total_tokens += tokens_in_batch

            if step >= 4: break

        # --- Phase 2: Memory Profiling ---
        with profile(
            activities=self.activities, schedule=self.prof_schedule,
            profile_memory=True, record_shapes=True
        ) as prof:
            for step, batch in enumerate(self.dataloader):
                batch.pop('label_names', None)

                if self.run_name == 'bert':
                    batch = {k: v.to(self.device) for k, v in batch.items()}

                outputs = self.model(**batch)
                loss = outputs.loss if self.run_name == 'bert' else outputs

                loss.backward()
                self.optimizer.step()
                self.optimizer.zero_grad()

                if self.device.type == 'cuda':
                    torch.cuda.synchronize()

                prof.step()
                if step >= 4: break

        avg_batch_time_ms = np.mean(step_times) * 1000
        throughput = total_tokens / np.sum(step_times)
        peak_mem_mb = self._extract_peak_memory(prof)

        return avg_batch_time_ms, peak_mem_mb, throughput

    def run_full_benchmark(self):
        """Executes both inference and training benchmarks and returns a unified report.

        Returns:
            dict: A dictionary containing latency, memory, throughput, and model size metrics.
        """

        inf_latency, inf_mem, inf_thru = self.benchmark_inference()
        train_time, train_mem, train_thru = self.benchmark_training()

        total_size_bytes = sum(t.element_size() * t.nelement() for t in self.model.state_dict().values())
        model_size_mb = total_size_bytes / (1024 ** 2)

        metric_dict = {
            'Inference/Latency_ms': inf_latency,
            'Inference/Peak_Memory_MB': inf_mem,
            'Inference/Throughput_TokensPerSec': inf_thru,
            'Training/BatchTime_ms': train_time,
            'Training/Peak_Memory_MB': train_mem,
            'Training/Throughput_TokensPerSec': train_thru,
            'Architecture/Model_Size_MB': model_size_mb
        }

        print(f"Full benchmark complete for {self.run_name}.\n")

        return metric_dict

if __name__ == '__main__':

    parser = argparse.ArgumentParser(
        description='Evaluate the two models on the test set and/or benchmark them against each other.'
        )

    # pass --no-test(or --no-benchmark) to disable any of them
    parser.add_argument(
        '--test',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Wether to evaluate the models on the test set(default: True).'
    )
    parser.add_argument(
        '--benchmark',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Wether to benchmark the models(default: True)'
    )
    args = parser.parse_args()

    setup_benchmark_environment()

    bert_results = {}
    bilstm_results = {}

    if args.test or args.benchmark: # make sure either is enabled
        test_df = read_pickle_df('test.pkl')

        bert_config = get_config('bert')
        bilstm_config = get_config('bilstm_crf')

        bert_model = load_bert_checkpoint(bert_config)
        bert_loader = get_bert_test_loader(
            test_df, False, 
            bert_config.val_batch_size
            )

        bilstm_model = load_bilstmcrf_checkpoint(bilstm_config)
        bilstm_loader = get_bilstmcrf_test_loader(
            test_df, False, 
            bilstm_config.val_batch_size
            )
    
    if args.test:
        bert_results = evaluate_model(
            model=bert_model,
            dataloader=bert_loader,
            device=DEFAULT_DEVICE,
            model_name='bert',
            print_results=True
        )

        bilstm_results = evaluate_model(
            model=bilstm_model,
            dataloader=bilstm_loader,
            device=DEFAULT_DEVICE,
            model_name='bilstm_crf',
            print_results=True
        )
        
        save_test_results(bert_config.results_dir, bert_results, 'BERT')
        save_test_results(bilstm_config.results_dir, bilstm_results, 'BiLSTM-CRF')
    
    if args.benchmark:
        # dummy values for lr
        bert_optimizer = torch.optim.Adam(
            bert_model.parameters(), 
            lr=1e-4
        )

        bilstm_optimizer = torch.optim.Adam(
            bilstm_model.parameters(), 
            lr=1e-4
        )

        # get new loaders to change the batch_size
        bert_loader = get_bert_test_loader(test_df, True)
        bilstm_loader = get_bilstmcrf_test_loader(test_df, True)

        bert_bn = NERBenchmarker(
            model=bert_model,
            dataloader=bert_loader,
            device=DEFAULT_DEVICE,
            run_name='bert',
            optimizer=bert_optimizer
        )

        bilstm_bn = NERBenchmarker(
            model=bilstm_model,
            dataloader=bilstm_loader,
            device=DEFAULT_DEVICE,
            run_name='bilstm_crf',
            optimizer=bilstm_optimizer
        )

        bert_bench_dict = bert_bn.run_full_benchmark()
        bilstm_bench_dict = bilstm_bn.run_full_benchmark()

        # collect the whole metrics in one dict
        bert_results.pop('cls_report')
        bilstm_results.pop('cls_report')
        
        bert_results.update(bert_bench_dict)
        bilstm_results.update(bilstm_bench_dict)

        plot_model_comparison(bert_results, bilstm_results, 
                            save_path=Path(__file__).resolve().parent / 'benchmark_results.png') # visualize
