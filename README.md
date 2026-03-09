# A03 — Evaluation Protocol (Bridge) and Pilot Baseline Reproduction

**Author:** Kenneth Peter Fernandes
**Course:** CISC-727: Advanced Research Explorations (ARE) - I
**Platform:** Kaggle Notebooks (2x NVIDIA T4 GPUs)

## How to Reproduce on Kaggle

### Step 1: Set Up the Notebook
1. Go to [Kaggle](https://www.kaggle.com) and create a **New Notebook**
2. Copy the code and markdown cells from `notebook/notebook.ipynb` into the Kaggle notebook

### Step 2: Enable GPU Accelerator
1. Click **Settings** (gear icon on the right sidebar)
2. Under **Accelerator**, select **GPU T4 x 2**
3. Click **Start Session** to initialize the GPU runtime

### Step 3: Execute the Notebook
1. Run each cell sequentially from top to bottom
2. The notebook will:
   - Download CIFAR-10 dataset automatically
   - Write a distributed training script (`dist_train.py`) to disk
   - Execute 9 experiment runs (R1–R9), each repeated 3 times
   - Generate 4 plots and save results to `/kaggle/working/results/`
3. Total runtime: approximately 30–45 minutes

### Step 4: Download Results
1. After all cells complete, results are saved in `/kaggle/working/results/`:
   - `results_summary.csv` — timing and throughput for all runs
   - `fa_relative_speedups.csv` — FlashAttention speedup per strategy
   - `fig1_time_per_step.png` — core hypothesis bar chart
   - `fig2_fa_relative_speedup.png` — FA speedup across strategies
   - `fig3_compute_comm_breakdown.png` — compute vs communication
   - `fig4_optimization_ablation.png` — AMP and overlap impact
2. Download the output files from **Output** tab on the right sidebar

## Run Plan

| Run ID | Strategy | Attention | Optimizations |
|--------|----------|-----------|---------------|
| R1 | Single GPU | Standard | None |
| R2 | Single GPU | FlashAttention | None |
| R3 | DDP (2 GPU) | Standard | None |
| R4 | DDP (2 GPU) | FlashAttention | None |
| R5 | FSDP (2 GPU) | Standard | None |
| R6 | FSDP (2 GPU) | FlashAttention | None |
| R7 | DDP (2 GPU) | FlashAttention | AMP |
| R8 | DDP (2 GPU) | FlashAttention | Overlap Compute/Comm |
| R9 | DDP (2 GPU) | FlashAttention | AMP + Overlap |

## How to Regenerate Plots/Tables

Re-run the notebook from the "Results" section onward. All plot and CSV generation cells are self-contained and read from the `all_results` dictionary populated during the run execution cells.

## Repository Structure

```
.
├── README.md                          # This file
├── requirements.txt                   # Python dependencies (Kaggle environment)
├── .gitignore
├── notebook/
│   └── notebook.ipynb                 # Main experiment notebook (runs on Kaggle)
├── configs/                           # YAML configs per Run ID
│   ├── base.yaml
│   ├── r1_single_gpu_standard.yaml
│   ├── r2_single_gpu_flash.yaml
│   ├── r3_ddp_standard.yaml
│   ├── r4_ddp_flash.yaml
│   ├── r5_fsdp_standard.yaml
│   ├── r6_fsdp_flash.yaml
│   ├── r7_ddp_flash_amp.yaml
│   ├── r8_ddp_flash_overlap.yaml
│   └── r9_ddp_flash_amp_overlap.yaml
├── docs/
│   ├── evaluation_protocol/           # Deliverable 1 (md + LaTeX + PDF)
│   ├── proposal_seed/                 # Proposal seed (md + LaTeX + PDF)
│   ├── recording_script.md            # Walkthrough recording script
│   ├── ai_usage_log.csv               # AI tool usage log
│   └── a02/                           # A02 literature review reference
└── results/                           # Saved plots, tables, logs from Kaggle
    ├── results_summary.csv
    ├── fa_relative_speedups.csv
    ├── fig1_time_per_step.png
    ├── fig2_fa_relative_speedup.png
    ├── fig3_compute_comm_breakdown.png
    └── fig4_optimization_ablation.png
```
