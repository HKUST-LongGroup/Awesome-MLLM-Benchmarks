# Awesome Multimodal Benchmarks

[![Paper](https://img.shields.io/badge/arXiv-2409.18142-b31b1b.svg)](https://arxiv.org/abs/2409.18142) [![Benchmarks](https://img.shields.io/badge/Benchmarks-358%20Peer--Reviewed%20(2024--2026)-blue.svg)](#table-of-contents) [![Pillars](https://img.shields.io/badge/Evaluation%20Pillars-5%20Pillars%20%7C%2022%20Subcategories-green.svg)](#taxonomy-overview) [![Data](https://img.shields.io/badge/Reproducible%20Corpus-CSV%20%26%20PDF-orange.svg)](#reproducible-corpus--taxonomy-data)

Official repository for **"A Survey on Multimodal Benchmarks: In the Era of Large AI Models"** (Frontiers of Computer Science revision / [arXiv:2409.18142](https://arxiv.org/abs/2409.18142)).

We systematically review **358 peer-reviewed multimodal benchmarks (2024–2026)** across **five core evaluation pillars**—**Understanding**, **Reasoning**, **Generation**, **Trustworthiness & Safety**, and **Application**—and audit dataset construction, quality-control pipelines, and cross-benchmark validity threats.

If you have any additions, corrections, or suggestions, please feel free to open an issue or submit a pull request.

## News

- **[2026-12]** Added newly accepted **AAAI 2027** multimodal benchmarks (**FLEX**, **IChart2Code**, **DashArena**, **ORIE-Bench (MorEdit)**, **WRBench**, **AV-SafetyBench**, and **S³E**) to the updated arXiv preprint and repository tables (marked `AAAI 2027`; the reproducible CSVs under [`data/`](data/) preserve the frozen 358-suite 2024–2026 statistical audit corpus).
- **[2026-11]** Major survey update! Expanded the repository to **358 peer-reviewed multimodal benchmarks (2024–2026)** across **5 evaluation pillars** and **22 subcategories** (`U1–U4`, `R1–R4`, `G1–G3`, `T1–T4`, `A1–A7`), along with reproducible corpus CSVs and the full supplementary taxonomy directory under [`data/`](data/). The earlier 2023–2024 list (215 entries) is preserved in [`ARCHIVE_2024.md`](ARCHIVE_2024.md).
- **[2024-09]** Initial release of our survey paper ([arXiv:2409.18142](https://arxiv.org/abs/2409.18142)) and benchmark list.

## Taxonomy Overview

![Survey Taxonomy Map](assets/survey_map.png)

| Pillar | Subcategories | Benchmarks | Focus |
| :--- | :--- | :---: | :--- |
| [**Understanding Benchmarks**](#understanding-benchmarks) | `U1–U4` (4) | **107** | Evaluates perceptual and contextual comprehension across single instances, multi-image/long contexts, temporal/streaming videos, and omni-modal audio-visual signals. |
| [**Reasoning Benchmarks**](#reasoning-benchmarks) | `R1–R4` (4) | **73** | Evaluates multimodal inference across outcome-based reasoning, visually grounded references, step-by-step solution traces, and reflective critique/self-improvement. |
| [**Generation Benchmarks**](#generation-benchmarks) | `G1–G3` (3) | **31** | Evaluates pure multimodal synthesis across constrained/creative verbal output, visual-to-code executable artifacts, and visual, interleaved, document, and spoken media. |
| [**Trustworthiness & Safety Benchmarks**](#trustworthiness--safety-benchmarks) | `T1–T4` (4) | **48** | Evaluates hallucination and factual grounding, safety alignment/calibration/unlearning, adversarial robustness and spurious correlations, and judge/reward/guardrail auditing. |
| [**Application Benchmarks**](#application-benchmarks) | `A1–A7` (7) | **99** | Evaluates deployment-oriented suites across Regime I interactive GUI and embodied agents (A1–A2) and Regime II knowledge-intensive specialist verticals (A3–A7). |
| **Total** | **22 subcategories** | **358** | Peer-reviewed multimodal benchmarks (2024–2026; cutoff Nov 2026) |

![Corpus Coverage](assets/corpus_coverage.png)

## Reproducible Corpus & Taxonomy Data

All 358 benchmark records, standardized 18-field feature matrices, and taxonomy placements are publicly released in [`data/`](data/):

- [`data/benchmark_metadata.csv`](data/benchmark_metadata.csv) — Full metadata, venues, URLs, modalities, construction/evaluation pipelines, and validity annotations (358 rows).
- [`data/taxonomy_placements.csv`](data/taxonomy_placements.csv) — Primary pillar/subcategory codes (`U1–U4`, `R1–R4`, `G1–G3`, `T1–T4`, `A1–A7`), protocol settings, and track mappings.
- [`data/section7_features.csv`](data/section7_features.csv) — Standardized 18-field feature matrix for cross-benchmark statistical analysis.
- [`data/supplementary_taxonomy.pdf`](data/supplementary_taxonomy.pdf) — Complete 358-benchmark taxonomy directory and schema reference.
- [`ARCHIVE_2024.md`](ARCHIVE_2024.md) — Archived 2023–2024 benchmark list from the earlier version of this repository.

## Citation (BibTeX)

If you find this survey or benchmark collection helpful, please consider citing our paper:

```bibtex
@article{li2024survey,
  title={A Survey on Multimodal Benchmarks: In the Era of Large AI Models},
  author={Li, Lin and Shao, Yihan and Chen, Guikun and Shi, Haochen and Lei, Jiaming and Shi, Hanrong and Xiao, Jun and Chen, Long},
  journal={arXiv preprint arXiv:2409.18142},
  year={2024}
}
```

## Table of Contents

- [**Understanding Benchmarks** (107)](#understanding-benchmarks)
  - [U1: Single-Instance Perception (Item-Level Evidence) (50)](#u1-single-instance-perception-item-level-evidence-50)
  - [U2: Multi-Image & Long-Context Understanding (Context Across Items) (23)](#u2-multi-image--long-context-understanding-context-across-items-23)
  - [U3: Temporal & Streaming Understanding (Evidence Across Time) (27)](#u3-temporal--streaming-understanding-evidence-across-time-27)
  - [U4: Audio-Visual & Omni-Modal Understanding (Evidence Across Signals) (7)](#u4-audio-visual--omni-modal-understanding-evidence-across-signals-7)
- [**Reasoning Benchmarks** (73)](#reasoning-benchmarks)
  - [R1: Outcome-Based Multimodal Reasoning (Conclusions) (50)](#r1-outcome-based-multimodal-reasoning-conclusions-50)
  - [R2: Visually Grounded Reasoning (Grounded References) (9)](#r2-visually-grounded-reasoning-grounded-references-9)
  - [R3: Chain-of-Thought & Process Reasoning (Solution Traces) (3)](#r3-chain-of-thought--process-reasoning-solution-traces-3)
  - [R4: Reflective Critique, Self-Improvement & Editing (Judgments & Updates) (11)](#r4-reflective-critique-self-improvement--editing-judgments--updates-11)
- [**Generation Benchmarks** (31)](#generation-benchmarks)
  - [G1: Instruction-Following & Creative Verbal Synthesis (5)](#g1-instruction-following--creative-verbal-synthesis-5)
  - [G2: Visual-to-Code & Executable Artifact Generation (8)](#g2-visual-to-code--executable-artifact-generation-8)
  - [G3: Visual, Interleaved, Document & Spoken Media Generation (18)](#g3-visual-interleaved-document--spoken-media-generation-18)
- [**Trustworthiness & Safety Benchmarks** (48)](#trustworthiness--safety-benchmarks)
  - [T1: Hallucination & Factual Grounding (18)](#t1-hallucination--factual-grounding-18)
  - [T2: Safety Alignment, Calibration & Unlearning (14)](#t2-safety-alignment-calibration--unlearning-14)
  - [T3: Adversarial Robustness & Spurious Correlations (6)](#t3-adversarial-robustness--spurious-correlations-6)
  - [T4: Judge, Reward & Guardrail Auditing (Companion Diagnostics) (10)](#t4-judge-reward--guardrail-auditing-companion-diagnostics-10)
- [**Application Benchmarks** (99)](#application-benchmarks)
  - [A1: Regime I — Digital Interaction, GUI & Games (19)](#a1-regime-i--digital-interaction-gui--games-19)
  - [A2: Regime I — Embodied AI & Autonomous Driving (37)](#a2-regime-i--embodied-ai--autonomous-driving-37)
  - [A3: Regime II — Medicine & Nutrition (12)](#a3-regime-ii--medicine--nutrition-12)
  - [A4: Regime II — Geographic Observation & Agriculture (6)](#a4-regime-ii--geographic-observation--agriculture-6)
  - [A5: Regime II — AI for Science, Research & Engineering (14)](#a5-regime-ii--ai-for-science-research--engineering-14)
  - [A6: Regime II — Education & Social Judgment (8)](#a6-regime-ii--education--social-judgment-8)
  - [A7: Regime II — Finance & Commerce (3)](#a7-regime-ii--finance--commerce-3)

> **Legend** — **Output**: `BI` (Binary/Yes-No), `MC` (Multiple-Choice), `DF` (Direct/Definite Format), `FREE` (Free-Form), `GEN` (Media/Artifact Generation). **Eval**: `Rule` (Rule/Programmatic), `LLM` (LLM/MLLM Judge), `Metric` (Learned/Statistical Metric), `Human` (Human Evaluation).

## Understanding Benchmarks

Evaluates perceptual and contextual comprehension across single instances, multi-image/long contexts, temporal/streaming videos, and omni-modal audio-visual signals. (**107 benchmarks**)

### U1: Single-Instance Perception (Item-Level Evidence) (50)

| # | Benchmark | Venue | Modality | Output | Eval | Links |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| 0 | **FLEX** *(New)* — Beyond Routing Saturation: A Long-Horizon Class-Incremental Perspective on Expert Routing in Multimodal Continual Instruction Tuning | AAAI 2027 | Image / Text | `MC DF` | `Rule` | [arXiv](https://arxiv.org/abs/2608.01437) |
| 1 | **HueManity** — HueManity: Probing Fine-Grained Visual Perception in MLLMs | ICLR 2026 | Image | `DF` | `Rule` | [📄 Paper](https://doi.org/10.1007/978-3-032-31930-2_13) · [arXiv](https://arxiv.org/abs/2506.03194) |
| 2 | **MME-Emotion** — MME-Emotion: A Holistic Evaluation Benchmark for Emotional Intelligence in Multimodal Large Language Models | ICLR 2026 | Video | `DF` | `Rule/LLM` | [📄 Paper](https://iclr.cc/virtual/2026/poster/10007409) · [arXiv](https://arxiv.org/abs/2508.09210) |
| 3 | **MMSU** — MMSU: A Massive Multi-task Spoken Language Understanding and Reasoning Benchmark | ICLR 2026 | Audio | `MC` | `Rule` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/34e278fbbd7d6d7d788c98065988e1a9-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2506.04779) · [💻 Code](https://github.com/dingdongwang/MMSU) |
| 4 | **UNICBench** — UNICBench: UNIfied Counting Benchmark for MLLM | CVPR 2026 | Image / Audio / Text | `DF` | `Rule` | [📄 Paper](https://arxiv.org/abs/2603.00595) |
| 5 | **VoiceBench** — VoiceBench: Benchmarking LLM-Based Voice Assistants | TACL 2026 | Audio | `MC DF FREE` | `Rule/LLM` | [📄 Paper](https://doi.org/10.1162/tacl.a.628) · [arXiv](https://arxiv.org/abs/2410.17196) |
| 6 | **ALM-bench** — All Languages Matter: Evaluating LMMs on Culturally Diverse 100 Languages | CVPR 2025 | Image / Text | `BI MC DF FREE` | `LLM` | [📄 Paper](https://doi.org/10.1109/CVPR52734.2025.01822) · [arXiv](https://arxiv.org/abs/2411.16508) |
| 7 | **CC-OCR** — CC-OCR: A Comprehensive and Challenging OCR Benchmark for Evaluating Large Multimodal Models in Literacy | ICCV 2025 | Image | `DF` | `Rule` | [📄 Paper](https://doi.org/10.1109/ICCV51701.2025.02019) · [arXiv](https://arxiv.org/abs/2412.02210) |
| 8 | **DLC-Bench** — Describe Anything: Detailed Localized Image and Video Captioning | ICCV 2025 | Image | `FREE` | `LLM` | [📄 Paper](https://doi.org/10.1109/ICCV51701.2025.02021) · [arXiv](https://arxiv.org/abs/2504.16072) |
| 9 | **EgoTextVQA** — EgoTextVQA: Towards Egocentric Scene-Text Aware Video Question Answering | CVPR 2025 | Video / Text | `FREE` | `Rule/LLM` | [📄 Paper](https://doi.org/10.1109/CVPR52734.2025.00319) · [arXiv](https://arxiv.org/abs/2502.07411) · [💻 Code](https://github.com/zhousheng97/EgoTextVQA) |
| 10 | **HR-Bench** — Divide, Conquer and Combine: A Training-Free Framework for High-Resolution Image Perception in Multimodal Large Language Models | AAAI 2025 | Image | `MC` | `Rule` | [📄 Paper](https://doi.org/10.1609/aaai.v39i8.32852) · [arXiv](https://arxiv.org/abs/2408.15556) · [💻 Code](https://github.com/DreamMr/HR-Bench) |
| 11 | **LMMs-Eval** — LMMs-Eval: Reality Check on the Evaluation of Large Multimodal Models | NAACL Findings 2025 | Image | `BI MC DF FREE` | `Rule/LLM` | [📄 Paper](https://doi.org/10.18653/v1/2025.findings-naacl.51) · [arXiv](https://arxiv.org/abs/2407.12772) · [💻 Code](https://github.com/EvolvingLMMs-Lab/lmms-eval) |
| 12 | **MDVP-Bench** — Draw-and-Understand: Leveraging Visual Prompts to Enable MLLMs to Comprehend What You Want | ICLR 2025 | Image | `FREE` | `LLM` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/727658ad24ba28e02dffd379bdc69448-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2403.20271) · [💻 Code](https://github.com/AFeng-x/Draw-and-Understand) |
| 13 | **MMAR** — MMAR: A Challenging Benchmark for Deep Reasoning in Speech, Audio, Music, and Their Mix | NeurIPS (D&B) 2025 | Audio | `MC` | `Rule` | [📄 Paper](https://doi.org/10.52202/085713-2252) · [arXiv](https://arxiv.org/abs/2505.13032) |
| 14 | **MMAU** — MMAU: A Massive Multi-Task Audio Understanding and Reasoning Benchmark | ICLR 2025 | Audio / Text | `MC` | `Rule` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/d36f208919582785db965fe648b9fe59-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2410.19168) |
| 15 | **MME-RealWorld** — MME-RealWorld: Could Your Multimodal LLM Challenge High-Resolution Real-World Scenarios that are Difficult for Humans? | ICLR 2025 | Image / Text | `MC` | `Rule` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/df29d63af05cb91d705cf06ba5945b9d-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2408.13257) |
| 16 | **MME-VideoOCR** — MME-VideoOCR: Evaluating OCR-Based Capabilities of Multimodal LLMs in Video Scenarios | NeurIPS (D&B) 2025 | Video / Text | `MC  DF` | `Rule/LLM` | [📄 Paper](https://doi.org/10.52202/085713-2779) · [arXiv](https://arxiv.org/abs/2505.21333) |
| 17 | **MMMB** — Parrot: Multilingual Visual Instruction Tuning | ICML 2025 | Image / Text | `BI  MC` | `Rule` | [📄 Paper](https://proceedings.mlr.press/v267/sun25ad.html) · [arXiv](https://arxiv.org/abs/2406.02539) · [💻 Code](https://github.com/AIDC-AI/Parrot) |
| 18 | **MMMU-Pro** — MMMU-Pro: A More Robust Multi-discipline Multimodal Understanding Benchmark | ACL 2025 | Image / Text | `MC` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2025.acl-long.736) · [arXiv](https://arxiv.org/abs/2409.02813) |
| 19 | **MTVQA** — MTVQA: Benchmarking Multilingual Text-Centric Visual Question Answering | ACL Findings 2025 | Image / Text | `DF` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2025.findings-acl.404) · [arXiv](https://arxiv.org/abs/2405.11985) · [💻 Code](https://github.com/bytedance/MTVQA) |
| 20 | **NegBench** — Vision-Language Models Do Not Understand Negation | CVPR 2025 | Image / Text | `DF  MC` | `Rule` | [📄 Paper](https://doi.org/10.1109/CVPR52734.2025.02757) · [arXiv](https://arxiv.org/abs/2501.09425) |
| 21 | **OCRBench v2** — OCRBench v2: An Improved Benchmark for Evaluating Large Multimodal Models on Visual Text Localization and Reasoning | NeurIPS (D&B) 2025 | Image / Text | `MC DF` | `Rule` | [📄 Paper](https://doi.org/10.52202/085713-3253) · [arXiv](https://arxiv.org/abs/2501.00321) |
| 22 | **ODV-Bench** — StreamForest: Efficient Online Video Understanding with Persistent Event Memory | NeurIPS 2025 | Video / Text | `MC` | `Rule` | [📄 Paper](https://doi.org/10.52202/085713-2547) · [arXiv](https://arxiv.org/abs/2509.24871) |
| 23 | **OmniDocBench** — OmniDocBench: Benchmarking Diverse PDF Document Parsing with Comprehensive Annotations | CVPR 2025 | Image | `DF` | `Rule` | [📄 Paper](https://doi.org/10.1109/CVPR52734.2025.02313) · [arXiv](https://arxiv.org/abs/2412.07626) · [💻 Code](https://github.com/opendatalab/OmniDocBench) |
| 24 | **PunchBench** — PunchBench: Benchmarking MLLMs in Multimodal Punchline Comprehension | ACL 2025 | Image / Text | `BI MC FREE` | `Rule/LLM` | [📄 Paper](https://doi.org/10.18653/v1/2025.acl-long.49) · [arXiv](https://arxiv.org/abs/2412.11906) |
| 25 | **Q-Bench-Video** — Q-Bench-Video: Benchmark the Video Quality Understanding of LMMs | CVPR 2025 | Video / Text | `BI MC FREE` | `Rule/LLM` | [📄 Paper](https://doi.org/10.1109/CVPR52734.2025.00307) · [arXiv](https://arxiv.org/abs/2409.20063) |
| 26 | **ShotBench** — ShotBench: Expert-Level Cinematic Understanding in Vision-Language Models | NeurIPS 2025 | Image / Video | `MC` | `Rule` | [📄 Paper](https://doi.org/10.52202/085713-4329) · [arXiv](https://arxiv.org/abs/2506.21356) |
| 27 | **UCIT** — HiDe-LLaVA: Hierarchical Decoupling for Continual Instruction Tuning of Multimodal Large Language Model | ACL 2025 | Image | `DF FREE` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2025.acl-long.666) · [arXiv](https://arxiv.org/abs/2503.12941) · [💻 Code](https://github.com/Ghy0501/HiDe-LLaVA) |
| 28 | **VideoRefer-Bench** — VideoRefer Suite: Advancing Spatial-Temporal Object Understanding with Video LLM | CVPR 2025 | Video / Text | `MC FREE` | `Rule/LLM` | [📄 Paper](https://doi.org/10.1109/CVPR52734.2025.01767) · [arXiv](https://arxiv.org/abs/2501.00599) |
| 29 | **VisA-D&R** — Towards Zero-Shot Anomaly Detection and Reasoning with Multimodal Large Language Models | CVPR 2025 | Image | `BI FREE` | `Rule/LLM` | [📄 Paper](https://doi.org/10.1109/CVPR52734.2025.01897) · [arXiv](https://arxiv.org/abs/2502.07601) |
| 30 | **WorldCuisines** — WorldCuisines: A Massive-Scale Benchmark for Multilingual and Multicultural Visual Question Answering on Global Cuisines | NAACL 2025 | Image / Text | `MC DF` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2025.naacl-long.167) · [arXiv](https://arxiv.org/abs/2410.12705) |
| 31 | **3D MM-Vet** — ShapeLLM: Universal 3D Object Understanding for Embodied Interaction | ECCV 2024 | 3D | `FREE` | `LLM` | [📄 Paper](https://doi.org/10.1007/978-3-031-72775-7_13) · [arXiv](https://arxiv.org/abs/2402.17766) |
| 32 | **AIR-Bench** — AIR-Bench: Benchmarking Large Audio-Language Models via Generative Comprehension | ACL 2024 | Audio / Text | `MC  FREE` | `LLM` | [📄 Paper](https://doi.org/10.18653/v1/2024.acl-long.109) · [arXiv](https://arxiv.org/abs/2402.07729) · [💻 Code](https://github.com/OFA-Sys/AIR-Bench) |
| 33 | **BLINK** — BLINK: Multimodal Large Language Models Can See but Not Perceive | ECCV 2024 | Image | `BI  MC` | `Rule` | [📄 Paper](https://doi.org/10.1007/978-3-031-73337-6_9) · [arXiv](https://arxiv.org/abs/2404.12390) · [💻 Code](https://github.com/zeyofu/BLINK_Benchmark) |
| 34 | **CulturalVQA** — Benchmarking Vision Language Models for Cultural Understanding | EMNLP 2024 | Image / Text | `DF` | `LLM` | [📄 Paper](https://doi.org/10.18653/v1/2024.emnlp-main.329) · [arXiv](https://arxiv.org/abs/2407.10920) |
| 35 | **CV-Bench** — Cambrian-1: A Fully Open, Vision-Centric Exploration of Multimodal LLMs | NeurIPS 2024 | Image | `MC` | `Rule` | [📄 Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/9ee3a664ccfeabc0da16ac6f1f1cfe59-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2406.16860) · [💻 Code](https://github.com/cambrian-mllm/cambrian) |
| 36 | **CVQA** — CVQA: Culturally-diverse Multilingual Visual Question Answering Benchmark | NeurIPS (D&B) 2024 | Image / Text | `MC` | `Rule` | [📄 Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/1568882ba1a50316e87852542523739c-Abstract-Datasets_and_Benchmarks_Track.html) · [arXiv](https://arxiv.org/abs/2406.05967) |
| 37 | **FABA-Bench** — Facial Affective Behavior Analysis with Instruction Tuning | ECCV 2024 | Image | `FREE` | `Rule` | [📄 Paper](https://doi.org/10.1007/978-3-031-72649-1_10) · [arXiv](https://arxiv.org/abs/2404.05052) · [💻 Code](https://github.com/JackYFL/EmoLA) |
| 38 | **Henna** — Peacock: A Family of Arabic Multimodal Large Language Models and Benchmarks | ACL 2024 | Image / Text | `FREE` | `LLM` | [📄 Paper](https://doi.org/10.18653/v1/2024.acl-long.689) · [arXiv](https://arxiv.org/abs/2403.01031) · [💻 Code](https://github.com/UBC-NLP/peacock) |
| 39 | **II-Bench** — II-Bench: An Image Implication Understanding Benchmark for Multimodal Large Language Models | NeurIPS (D&B) 2024 | Image | `MC` | `Rule` | [📄 Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/52764eb83bf0a0bd32766ce5c01612e5-Abstract-Datasets_and_Benchmarks_Track.html) · [arXiv](https://arxiv.org/abs/2406.05862) · [💻 Code](https://github.com/II-Bench/II-Bench) |
| 40 | **ImageWikiQA** — Why are Visually-Grounded Language Models Bad at Image Classification? | NeurIPS 2024 | Image / Text | `MC` | `Rule` | [📄 Paper](https://doi.org/10.52202/079017-1639) · [arXiv](https://arxiv.org/abs/2405.18415) |
| 41 | **ImplicitAVE** — ImplicitAVE: An Open-Source Dataset and Multimodal LLMs Benchmark for Implicit Attribute Value Extraction | ACL Findings 2024 | Image | `MC` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2024.findings-acl.20) · [arXiv](https://arxiv.org/abs/2404.15592) · [💻 Code](https://github.com/HenryPengZou/ImplicitAVE) |
| 42 | **IT** — Image Textualization: An Automatic Framework for Generating Rich and Detailed Image Descriptions | NeurIPS (D&B) 2024 | Image | `BI FREE` | `Rule` | [📄 Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c37d94c04effc86d72ab2258ba9b76c7-Abstract-Datasets_and_Benchmarks_Track.html) · [arXiv](https://arxiv.org/abs/2406.07502) |
| 43 | **LLaNA** — LLaNA: Large Language and NeRF Assistant | NeurIPS 2024 | 3D / Text | `FREE` | `Rule` | [📄 Paper](https://doi.org/10.52202/079017-0036) · [arXiv](https://arxiv.org/abs/2406.11840) |
| 44 | **MM-SAP** — MM-SAP: A Comprehensive Benchmark for Assessing Self-Awareness of Multimodal Large Language Models in Perception | ACL 2024 | Image / Text | `MC` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2024.acl-long.498) · [arXiv](https://arxiv.org/abs/2401.07529) · [💻 Code](https://github.com/YHWmz/MM-SAP) |
| 45 | **MMStar** — Are We on the Right Way for Evaluating Large Vision-Language Models? | NeurIPS 2024 | Image / Text | `MC` | `Rule` | [📄 Paper](https://doi.org/10.52202/079017-0850) · [arXiv](https://arxiv.org/abs/2403.20330) · [💻 Code](https://github.com/MMStar-Benchmark/MMStar) |
| 46 | **MMT-Bench** — MMT-Bench: A Comprehensive Multimodal Benchmark for Evaluating Large Vision-Language Models Towards Multitask AGI | ICML 2024 | Image | `MC` | `Rule` | [📄 Paper](https://proceedings.mlr.press/v235/ying24a.html) · [arXiv](https://arxiv.org/abs/2404.16006) · [💻 Code](https://github.com/OpenGVLab/MMT-Bench) |
| 47 | **MMVP** — Eyes Wide Shut? Exploring the Visual Shortcomings of Multimodal LLMs | CVPR 2024 | Image | `BI  MC` | `Rule` | [📄 Paper](https://doi.org/10.1109/CVPR52733.2024.00914) · [arXiv](https://arxiv.org/abs/2401.06209) · [💻 Code](https://github.com/tsb0601/MMVP) |
| 48 | **MUIE** — Recognizing Everything from All Modalities at Once: Grounded Multimodal Universal Information Extraction | ACL Findings 2024 | Image / Video / Audio / Text | `DF` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2024.findings-acl.863) · [arXiv](https://arxiv.org/abs/2406.03701) · [💻 Code](https://github.com/scofield7419/MUIE-REAMO) |
| 49 | **NaturalBench** — NaturalBench: Evaluating Vision-Language Models on Natural Adversarial Samples | NeurIPS (D&B) 2024 | Image / Text | `BI MC` | `Rule` | [📄 Paper](https://doi.org/10.52202/079017-0542) · [arXiv](https://arxiv.org/abs/2410.14669) · [💻 Code](https://github.com/Baiqi-Li/NaturalBench) |
| 50 | **Q-Bench+** — Q-Bench+: A Benchmark for Multi-Modal Foundation Models on Low-Level Vision From Single Images to Pairs | IEEE TPAMI 2024 | Image / Text | `BI MC DF FREE` | `Rule/LLM` | [📄 Paper](https://doi.org/10.1109/TPAMI.2024.3445770) · [arXiv](https://arxiv.org/abs/2402.07116) · [💻 Code](https://github.com/Q-Future/Q-Bench) |

### U2: Multi-Image & Long-Context Understanding (Context Across Items) (23)

| # | Benchmark | Venue | Modality | Output | Eval | Links |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | **Demo-ICL-Bench** — Demo-ICL: In-Context Learning for Procedural Video Knowledge Acquisition | EMNLP Findings 2026 | Video | `MC` | `Rule` | [📄 Paper](https://doi.org/10.18653/2026.findings-emnlp.732) · [arXiv](https://arxiv.org/abs/2602.08439) |
| 2 | **LongVLBench** — VLZip: Unified Visual and Textual Compression for Interleaved Long-Context Modeling | ECCV 2026 | Image / Text | `BI DF FREE` | `LLM` | [📄 Paper](https://doi.org/10.1007/978-3-032-37550-6_11) · [arXiv](https://arxiv.org/abs/2608.08630) · [💻 Code](https://github.com/ShareLab-SII/VLZip) |
| 3 | **Persona-MME** — PersonaVLM: Long-Term Personalized Multimodal LLMs | CVPR 2026 | Image / Text | `MC` | `Rule` | [📄 Paper](https://cvpr.thecvf.com/virtual/2026/poster/38014) · [arXiv](https://arxiv.org/abs/2604.13074) |
| 4 | **TokenSwap-Bench** — TokenSwap: Benchmarking and Reducing the Modality Gap in Multimodal LLMs | NeurIPS 2026 | Image / Text | `MC DF` | `Rule` | [📄 Paper](https://neurips.cc/virtual/2026/poster/152684) · [arXiv](https://arxiv.org/abs/2607.28640) |
| 5 | **LongDocURL** — LongDocURL: a Comprehensive Multimodal Long Document Benchmark Integrating Understanding, Reasoning, and Locating | ACL 2025 | Image / Text | `DF FREE` | `Rule/LLM` | [📄 Paper](https://doi.org/10.18653/v1/2025.acl-long.57) · [arXiv](https://arxiv.org/abs/2412.18424) |
| 6 | **MC-Bench** — MC-Bench: A Benchmark for Multi-Context Visual Grounding in the Era of MLLMs | ICCV 2025 | Image | `DF` | `Rule` | [📄 Paper](https://doi.org/10.1109/ICCV51701.2025.01642) · [arXiv](https://arxiv.org/abs/2410.12332) |
| 7 | **MIR** — From Easy to Hard: The MIR Benchmark for Progressive Interleaved Multi-Image Reasoning | ICCV 2025 | Image / Text | `MC` | `LLM` | [📄 Paper](https://doi.org/10.1109/ICCV51701.2025.00088) · [arXiv](https://arxiv.org/abs/2509.17040) |
| 8 | **MMIU** — MMIU: Multimodal Multi-image Understanding for Evaluating Large Vision-Language Models | ICLR 2025 | Image | `MC` | `Rule` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5f92032278b1c70946e0b753068de51e-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2408.02718) · [💻 Code](https://github.com/OpenGVLab/MMIU) |
| 9 | **MMNeedle** — Multimodal Needle in a Haystack: Benchmarking Long-Context Capability of Multimodal Large Language Models | NAACL 2025 | Image / Text | `DF` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2025.naacl-long.166) · [arXiv](https://arxiv.org/abs/2406.11230) · [💻 Code](https://github.com/Wang-ML-Lab/multimodal-needle-in-a-haystack) |
| 10 | **MRAG-Bench** — MRAG-Bench: Vision-Centric Evaluation for Retrieval-Augmented Multimodal Models | ICLR 2025 | Image / Text | `MC` | `Rule` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ee46288ab2aaf5c6e53aebebe719712c-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2410.08182) |
| 11 | **MTMEUR** — Beyond Emotion Recognition: A Multi-Turn Multimodal Emotion Understanding and Reasoning Benchmark | ACM MM 2025 | Video | `MC` | `Rule` | [📄 Paper](https://doi.org/10.1145/3746027.3755726) · [arXiv](https://arxiv.org/abs/2508.16859) |
| 12 | **MuirBench** — MuirBench: A Comprehensive Benchmark for Robust Multi-image Understanding | ICLR 2025 | Image / Text | `MC` | `Rule` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/9cf6139382f98623d08cc595622f3fb1-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2406.09411) · [💻 Code](https://github.com/muirbench/MuirBench) |
| 13 | **OHRBench** — OCR Hinders RAG: Evaluating the Cascading Impact of OCR on Retrieval-Augmented Generation | ICCV 2025 | Image / Text | `DF FREE` | `Rule/LLM` | [📄 Paper](https://doi.org/10.1109/iccv51701.2025.01620) · [arXiv](https://arxiv.org/abs/2412.02592) |
| 14 | **VL-ICLBench** — VL-ICL Bench: The Devil in the Details of Multimodal In-Context Learning | ICLR 2025 | Image | `BI DF` | `Rule/LLM` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/f8a2070082ad05b4deeff4ffb4312a6f-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2403.13164) · [💻 Code](https://github.com/ys-zong/VL-ICL) |
| 15 | **CODIS** — CODIS: Benchmarking Context-Dependent Visual Comprehension for Multimodal Large Language Models | ACL 2024 | Image / Text | `MC  FREE` | `Human/LLM` | [📄 Paper](https://doi.org/10.18653/v1/2024.acl-long.573) · [arXiv](https://arxiv.org/abs/2402.13607) |
| 16 | **ICCA** — Talk Less, Interact Better: Evaluating In-context Conversational Adaptation in Multimodal LLMs | COLM 2024 | NR | `MC FREE` | `Rule` | [📄 Paper](https://openreview.net/forum?id=lVOw78nYXS) · [arXiv](https://arxiv.org/abs/2408.01417) · [💻 Code](https://github.com/lil-lab/ICCA) |
| 17 | **Mantis-Eval** — MANTIS: Interleaved Multi-Image Instruction Tuning | TMLR 2024 | Image / Text | `MC DF` | `Rule` | [📄 Paper](https://openreview.net/pdf?id=skLtdUVaJa) · [arXiv](https://arxiv.org/abs/2405.01483) |
| 18 | **Mementos** — Mementos: A Comprehensive Benchmark for Multimodal Large Language Model Reasoning over Image Sequences | ACL 2024 | Image | `FREE` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2024.acl-long.25) · [arXiv](https://arxiv.org/abs/2401.10529) · [💻 Code](https://github.com/umd-huang-lab/Mementos) |
| 19 | **MICBench** — Towards Open-Ended Visual Quality Comparison | ECCV 2024 | Image | `BI MC` | `Rule` | [📄 Paper](https://doi.org/10.1007/978-3-031-72646-0_21) · [arXiv](https://arxiv.org/abs/2402.16641) |
| 20 | **MileBench** — MileBench: Benchmarking MLLMs in Long Context | COLM 2024 | Image / Text | `MC DF FREE` | `Rule` | [📄 Paper](https://openreview.net/forum?id=Uhwze2LEwq) · [arXiv](https://arxiv.org/abs/2404.18532) · [💻 Code](https://github.com/MileBench/MileBench) |
| 21 | **MM-NIAH** — Needle In A Multimodal Haystack | NeurIPS (D&B) 2024 | Image / Text | `MC DF FREE` | `Rule` | [📄 Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/24a8968affe71ffe4067d022b9d16566-Abstract-Datasets_and_Benchmarks_Track.html) · [arXiv](https://arxiv.org/abs/2406.07230) · [💻 Code](https://github.com/OpenGVLab/MM-NIAH) |
| 22 | **MMDU** — MMDU: A Multi-Turn Multi-Image Dialog Understanding Benchmark and Instruction-Tuning Dataset for LVLMs | NeurIPS (D&B) 2024 | Image / Text | `FREE` | `LLM` | [📄 Paper](https://doi.org/10.52202/079017-0278) · [arXiv](https://arxiv.org/abs/2406.11833) · [💻 Code](https://github.com/Liuziyu77/MMDU) |
| 23 | **MMLongBench-Doc** — MMLongBench-Doc: Benchmarking Long-context Document Understanding with Visualizations | NeurIPS (D&B) 2024 | Image / Text | `DF FREE` | `Rule/LLM` | [📄 Paper](https://doi.org/10.52202/079017-3041) · [arXiv](https://arxiv.org/abs/2407.01523) |

### U3: Temporal & Streaming Understanding (Evidence Across Time) (27)

| # | Benchmark | Venue | Modality | Output | Eval | Links |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | **Inf-Streams-Eval** — StreamingVLM: Real-Time Understanding for Infinite Video Streams | ICLR 2026 | Video | `FREE` | `LLM` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6445dd88ebb9a6a3afa0b126ad87fe41-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2510.09608) · [💻 Code](https://github.com/mit-han-lab/streaming-vlm) |
| 2 | **MA-Bench** — MA-Bench: Towards Fine-grained Micro-Action Understanding | CVPR 2026 | Video | `MC FREE` | `Rule/LLM` | [📄 Paper](https://arxiv.org/abs/2603.26586) |
| 3 | **TimeLens-Bench** — TimeLens: Rethinking Video Temporal Grounding with Multimodal LLMs | CVPR 2026 | Video | `DF` | `Rule` | [📄 Paper](https://cvpr.thecvf.com/virtual/2026/poster/39512) · [arXiv](https://arxiv.org/abs/2512.14698) |
| 4 | **Video-MMMU** — Video-MMMU: Evaluating Knowledge Acquisition from Multidisciplinary Professional Videos | ACL 2026 | Video / Text | `MC DF` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2026.acl-long.1281) · [arXiv](https://arxiv.org/abs/2501.13826) |
| 5 | **VSI-Bench-Debiased** — Benchmark Designers Should "Train on the Test Set" to Expose Exploitable Non-Visual Shortcuts | COLM 2026 | Video / Text | `MC DF` | `Rule` | [📄 Paper](https://proceedings.colm.cc/paper_files/paper/2026/hash/d58e9f7de6fa20132692a15090f937aa-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2511.04655) |
| 6 | **ADLMCQ** — LLAVIDAL: A Large LAnguage VIsion Model for Daily Activities of Living | CVPR 2025 | Video | `MC FREE` | `Rule/LLM` | [📄 Paper](https://doi.org/10.1109/CVPR52734.2025.02263) · [arXiv](https://arxiv.org/abs/2406.09390) |
| 7 | **EgoExoBench** — EgoExoBench: A Benchmark for First- and Third-person View Video Understanding in MLLMs | NeurIPS (D&B) 2025 | Video | `MC` | `Rule` | [📄 Paper](https://doi.org/10.52202/085713-3891) · [arXiv](https://arxiv.org/abs/2507.18342) |
| 8 | **EgoGazeVQA** — In the Eye of MLLM: Benchmarking Egocentric Video Intent Understanding with Gaze-Guided Prompting | NeurIPS (D&B) 2025 | Video / Text | `MC` | `Rule` | [📄 Paper](https://doi.org/10.52202/085713-3659) · [arXiv](https://arxiv.org/abs/2509.07447) |
| 9 | **FAVOR-Bench** — FAVOR-Bench: A Comprehensive Benchmark for Fine-Grained Video Motion Understanding | NeurIPS (D&B) 2025 | Video | `MC FREE` | `Rule/LLM` | [📄 Paper](https://doi.org/10.52202/085713-4791) · [arXiv](https://arxiv.org/abs/2503.14935) |
| 10 | **HIVAU-70k** — Holmes-VAU: Towards Long-term Video Anomaly Understanding at Any Granularity | CVPR 2025 | Video | `DF FREE` | `Rule` | [📄 Paper](https://doi.org/10.1109/CVPR52734.2025.01292) · [arXiv](https://arxiv.org/abs/2412.06171) · [💻 Code](https://github.com/pipixin321/HolmesVAU) |
| 11 | **LongAudioBench** — Audio Flamingo 2: An Audio-Language Model with Long-Audio Understanding and Expert Reasoning Abilities | ICML 2025 | Audio | `MC FREE` | `LLM` | [📄 Paper](https://proceedings.mlr.press/v267/ghosh25b.html) · [arXiv](https://arxiv.org/abs/2503.03983) |
| 12 | **LVBench** — LVBench: An Extreme Long Video Understanding Benchmark | ICCV 2025 | Video / Text | `MC` | `Rule` | [📄 Paper](https://doi.org/10.1109/ICCV51701.2025.02131) · [arXiv](https://arxiv.org/abs/2406.08035) |
| 13 | **MLVU** — MLVU: Benchmarking Multi-task Long Video Understanding | CVPR 2025 | Video | `MC  FREE` | `Rule/LLM` | [📄 Paper](https://doi.org/10.1109/CVPR52734.2025.01278) · [arXiv](https://arxiv.org/abs/2406.04264) |
| 14 | **OVO-Bench** — OVO-Bench: How Far is Your Video-LLMs from Real-World Online Video Understanding? | CVPR 2025 | Video / Text | `BI MC DF` | `Rule` | [📄 Paper](https://doi.org/10.1109/CVPR52734.2025.01761) · [arXiv](https://arxiv.org/abs/2501.05510) · [💻 Code](https://github.com/JoeLeelyf/OVO-Bench) |
| 15 | **RTV-Bench** — RTV-Bench: Benchmarking MLLM Continuous Perception, Understanding and Reasoning through Real-Time Video | NeurIPS (D&B) 2025 | Video | `MC` | `Rule` | [📄 Paper](https://doi.org/10.52202/085713-0600) · [arXiv](https://arxiv.org/abs/2505.02064) |
| 16 | **SPORTU** — SPORTU: A Comprehensive Sports Understanding Benchmark for Multimodal Large Language Models | ICLR 2025 | Video / Text | `MC` | `Rule` | [📄 Paper](https://arxiv.org/abs/2410.08474) |
| 17 | **V-NIAH** — Long Context Transfer from Language to Vision | TMLR 2025 | Video | `MC DF` | `Rule` | [📄 Paper](https://openreview.net/forum?id=30RAWQVGlx) · [arXiv](https://arxiv.org/abs/2406.16852) · [💻 Code](https://github.com/EvolvingLMMs-Lab/LongVA) |
| 18 | **VDC** — AuroraCap: Efficient, Performant Video Detailed Captioning and a New Benchmark | ICLR 2025 | Video | `FREE` | `LLM` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/2aebc17b683792a17dd4a24fcb038ba6-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2410.03051) |
| 19 | **VidComposition** — VidComposition: Can MLLMs Analyze Compositions in Compiled Videos? | CVPR 2025 | Video | `MC` | `Rule` | [📄 Paper](https://doi.org/10.1109/cvpr52734.2025.00794) · [arXiv](https://arxiv.org/abs/2411.10979) |
| 20 | **Video-MME** — Video-MME: The First-Ever Comprehensive Evaluation Benchmark of Multi-modal LLMs in Video Analysis | CVPR 2025 | Video / Audio / Text | `MC` | `Rule` | [📄 Paper](https://doi.org/10.1109/CVPR52734.2025.02245) · [arXiv](https://arxiv.org/abs/2405.21075) · [💻 Code](https://github.com/BradyFU/Video-MME) |
| 21 | **VideoNIAH** — Needle In A Video Haystack: A Scalable Synthetic Evaluator for Video MLLMs | ICLR 2025 | Video | `MC` | `Rule` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/f7b77476d89d5fb58aeb77691d2f40f5-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2406.09367) · [💻 Code](https://github.com/joez17/VideoNIAH) |
| 22 | **HourVideo** — HourVideo: 1-Hour Video-Language Understanding | NeurIPS (D&B) 2024 | Video | `MC` | `Rule` | [📄 Paper](https://doi.org/10.52202/079017-1684) · [arXiv](https://arxiv.org/abs/2411.04998) |
| 23 | **LongVideoBench** — LongVideoBench: A Benchmark for Long-context Interleaved Video-Language Understanding | NeurIPS (D&B) 2024 | Video / Text | `MC` | `Rule` | [📄 Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/329ad516cf7a6ac306f29882e9c77558-Abstract-Datasets_and_Benchmarks_Track.html) · [arXiv](https://arxiv.org/abs/2407.15754) |
| 24 | **MuChoMusic** — MuChoMusic: Evaluating Music Understanding in Multimodal Audio-Language Models | ISMIR 2024 | Audio / Text | `MC` | `Rule` | [📄 Paper](https://doi.org/10.5281/zenodo.14877459) · [arXiv](https://arxiv.org/abs/2408.01337) · [💻 Code](https://github.com/mulab-mir/muchomusic) |
| 25 | **OSCaR** — OSCaR: Object State Captioning and State Change Representation | NAACL Findings 2024 | Video | `FREE` | `Human/Rule/LLM` | [📄 Paper](https://doi.org/10.18653/v1/2024.findings-naacl.226) · [arXiv](https://arxiv.org/abs/2402.17128) · [💻 Code](https://github.com/nguyennm1024/OSCaR) |
| 26 | **TempCompass** — TempCompass: Do Video LLMs Really Understand Videos? | ACL Findings 2024 | Video | `BI  MC  FREE` | `Rule/LLM` | [📄 Paper](https://doi.org/10.18653/v1/2024.findings-acl.517) · [arXiv](https://arxiv.org/abs/2403.00476) · [💻 Code](https://github.com/llyx97/TempCompass) |
| 27 | **Vript-Hard** — Vript: A Video Is Worth Thousands of Words | NeurIPS (D&B) 2024 | Video | `MC DF FREE` | `Rule/LLM` | [📄 Paper](https://doi.org/10.52202/079017-1824) · [arXiv](https://arxiv.org/abs/2406.06040) · [💻 Code](https://github.com/mutonix/Vript) |

### U4: Audio-Visual & Omni-Modal Understanding (Evidence Across Signals) (7)

| # | Benchmark | Venue | Modality | Output | Eval | Links |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | **HLR-AVSceneQA** — Hear, Localize, and Reason: Spatially Aware Scene Understanding for Audio-Visual LLMs | NeurIPS 2026 | Video / Audio | `MC FREE` | `Rule/LLM` | [📄 Paper](https://arxiv.org/abs/2610.21588) |
| 2 | **OmniVideoBench** — OmniVideoBench: Towards Audio-Visual Understanding Evaluation for Omni MLLMs | ICLR 2026 | Video / Audio / Text | `MC` | `Rule` | [📄 Paper](https://iclr.cc/virtual/2026/poster/10010256) · [arXiv](https://arxiv.org/abs/2510.10689) |
| 3 | **WorldSense** — WorldSense: Evaluating Real-world Omnimodal Understanding for Multimodal LLMs | ICLR 2026 | Video / Audio / Text | `MC` | `Rule` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/55dc32df563a35bf406717fb52c118d5-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2502.04326) |
| 4 | **AVUT** — Audio-centric Video Understanding Benchmark without Text Shortcut | EMNLP 2025 | Video / Audio | `MC  FREE` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2025.emnlp-main.333) · [arXiv](https://arxiv.org/abs/2503.19951) · [💻 Code](https://github.com/lark-png/AVUT) |
| 5 | **CA-MER** — Benchmarking and Bridging Emotion Conflicts for Multimodal Emotion Reasoning | ACM MM 2025 | Video / Audio | `DF` | `Rule/LLM` | [📄 Paper](https://doi.org/10.1145/3746027.3754856) · [arXiv](https://arxiv.org/abs/2508.01181) |
| 6 | **MCUB** — Model Composition for Multimodal Large Language Models | ACL 2024 | Image / Audio / 3D | `MC` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2024.acl-long.606) · [arXiv](https://arxiv.org/abs/2402.12750) · [💻 Code](https://github.com/THUNLP-MT/ModelCompose) |
| 7 | **OmniBench** — OmniBench: Towards The Future of Universal Omni-Language Models | NeurIPS (D&B) 2024 | Image / Audio / Text | `MC` | `Rule` | [📄 Paper](https://doi.org/10.52202/085713-1036) · [arXiv](https://arxiv.org/abs/2409.15272) |

## Reasoning Benchmarks

Evaluates multimodal inference across outcome-based reasoning, visually grounded references, step-by-step solution traces, and reflective critique/self-improvement. (**73 benchmarks**)

### R1: Outcome-Based Multimodal Reasoning (Conclusions) (50)

| # | Benchmark | Venue | Modality | Output | Eval | Links |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | **Humanity's Last Exam** — A benchmark of expert-level academic questions to assess AI capabilities | Nature 2026 | Image / Text | `MC DF` | `LLM` | [📄 Paper](https://doi.org/10.1038/s41586-025-09962-4) · [arXiv](https://arxiv.org/abs/2501.14249) |
| 2 | **MMSI-Bench** — MMSI-Bench: A Benchmark for Multi-Image Spatial Intelligence | ICLR 2026 | Image / Text | `MC` | `Rule` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/fe5d4bd3e2af823701b5d8f70a3c7602-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2505.23764) |
| 3 | **PAI-Bench** — PAI-Bench: A Comprehensive Benchmark For Physical AI | CVPR 2026 | Video | `BI MC FREE` | `Rule/LLM` | [📄 Paper](https://cvpr.thecvf.com/virtual/2026/poster/38430) · [arXiv](https://arxiv.org/abs/2512.01989) |
| 4 | **QuantiPhy** — QuantiPhy: A Quantitative Benchmark Evaluating Physical Reasoning Abilities of Vision-Language Models | CVPR 2026 | Video / Text | `DF` | `Rule` | [📄 Paper](https://cvpr.thecvf.com/virtual/2026/poster/37408) · [arXiv](https://arxiv.org/abs/2512.19526) |
| 5 | **SEED-Bench-R1** — GRPO-CARE: Consistency-Aware Reinforcement Learning for Multimodal Reasoning | ACL Findings 2026 | Video / Text | `MC` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2026.findings-acl.210) · [arXiv](https://arxiv.org/abs/2506.16141) |
| 6 | **SpaCE-10** — SpaCE-10: A Comprehensive Benchmark for Multimodal Large Language Models in Compositional Spatial Intelligence | ICLR 2026 | Image / Video / 3D | `MC` | `Rule` | [📄 Paper](https://arxiv.org/abs/2506.07966) |
| 7 | **VideoThinkBench** — Thinking with Video: Video Generation as a Promising Multimodal Reasoning Paradigm | CVPR 2026 | Text | `MC DF` | `Human/Rule/LLM` | [📄 Paper](https://cvpr.thecvf.com/virtual/2026/poster/39525) · [arXiv](https://arxiv.org/abs/2511.04570) |
| 8 | **VisRes Bench** — VisRes Bench: On Evaluating the Visual Reasoning Capabilities of VLMs | CVPR 2026 | Image | `MC` | `Rule` | [📄 Paper](https://arxiv.org/abs/2512.21194) |
| 9 | **VisuLogic** — VisuLogic: A Benchmark for Evaluating Visual Reasoning in Multi-modal Large Language Models | ICLR 2026 | Image / Text | `MC` | `Rule` | [📄 Paper](https://iclr.cc/virtual/2026/poster/10007560) · [arXiv](https://arxiv.org/abs/2504.15279) |
| 10 | **3DSRBench** — 3DSRBench: A Comprehensive 3D Spatial Reasoning Benchmark | ICCV 2025 | Image | `BI MC` | `Rule` | [📄 Paper](https://doi.org/10.1109/ICCV51701.2025.00651) · [arXiv](https://arxiv.org/abs/2412.07825) |
| 11 | **CFMM** — Look Before You Decide: Prompting Active Deduction of MLLMs for Assumptive Reasoning | ACM MM 2025 | Image / Text | `MC` | `Rule` | [📄 Paper](https://doi.org/10.1145/3746027.3754720) · [arXiv](https://arxiv.org/abs/2404.12966) |
| 12 | **ChartQAPro** — ChartQAPro: A More Diverse and Challenging Benchmark for Chart Question Answering | ACL Findings 2025 | Image / Text | `BI MC DF` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2025.findings-acl.978) · [arXiv](https://arxiv.org/abs/2504.05506) · [💻 Code](https://github.com/vis-nlp/ChartQAPro) |
| 13 | **ChartX** — ChartX and ChartVLM: A Versatile Benchmark and Foundation Model for Complicated Chart Reasoning | IEEE TIP 2025 | Image / Text | `DF FREE` | `Rule/LLM` | [📄 Paper](https://doi.org/10.1109/TIP.2025.3607618) · [arXiv](https://arxiv.org/abs/2402.12185) · [💻 Code](https://github.com/Alpha-Innovator/ChartVLM) |
| 14 | **DynaMath** — DynaMath: A Dynamic Visual Benchmark for Evaluating Mathematical Reasoning Robustness of Vision Language Models | ICLR 2025 | Image / Text | `MC DF` | `Rule` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/78b248ea6f627431bba5029d92be8a3d-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2411.00836) |
| 15 | **EEE-Bench** — EEE-Bench: A Comprehensive Multimodal Electrical And Electronics Engineering Benchmark | CVPR 2025 | Image / Text | `MC DF` | `Rule` | [📄 Paper](https://doi.org/10.1109/cvpr52734.2025.01245) · [arXiv](https://arxiv.org/abs/2411.01492) |
| 16 | **EMMA** — Can MLLMs Reason in Multimodality? EMMA: An Enhanced MultiModal ReAsoning Benchmark | ICML 2025 | Image / Text | `MC DF` | `Rule` | [📄 Paper](https://proceedings.mlr.press/v267/hao25a.html) · [arXiv](https://arxiv.org/abs/2501.05444) |
| 17 | **MATHCHECK-GEO** — Is Your Model Really A Good Math Reasoner? Evaluating Mathematical Reasoning with Checklist | ICLR 2025 | Image / Text | `BI DF` | `Rule` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/54d2d38a56a74387d5916ee40e462295-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2407.08733) · [💻 Code](https://github.com/PremiLab-Math/MathCheck) |
| 18 | **MicroVQA** — MicroVQA: A Multimodal Reasoning Benchmark for Microscopy-Based Scientific Research | CVPR 2025 | Image / Text | `MC` | `Rule` | [📄 Paper](https://doi.org/10.1109/CVPR52734.2025.01821) · [arXiv](https://arxiv.org/abs/2503.13399) |
| 19 | **MMVU** — MMVU: Measuring Expert-Level Multi-Discipline Video Understanding | CVPR 2025 | Video / Text | `MC FREE` | `LLM` | [📄 Paper](https://doi.org/10.1109/CVPR52734.2025.00793) · [arXiv](https://arxiv.org/abs/2501.12380) |
| 20 | **MMWorld** — MMWorld: Towards Multi-discipline Multi-faceted World Model Evaluation in Videos | ICLR 2025 | Video / Audio / Text | `MC` | `Rule/LLM` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/4364fef031fdf7bfd9d1c9c56b287084-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2406.08407) · [💻 Code](https://github.com/eric-ai-lab/MMWorld) |
| 21 | **MULTI** — MULTI: Multimodal Understanding Leaderboard with Text and Images | Sci. China Inf. Sci. 2025 | Image / Text | `MC DF FREE` | `Rule` | [📄 Paper](https://doi.org/10.1007/s11432-024-4602-x) · [arXiv](https://arxiv.org/abs/2402.03173) · [💻 Code](https://github.com/OpenDFM/MULTI-Benchmark) |
| 22 | **PhysBench** — PhysBench: Benchmarking and Enhancing Vision-Language Models for Physical World Understanding | ICLR 2025 | Image / Video | `MC` | `Rule` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/f38cb4cf9a5eaa92b3cfa481832719c6-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2501.16411) |
| 23 | **R1-Onevision-Bench** — R1-Onevision: Advancing Generalized Multimodal Reasoning Through Cross-Modal Formalization | ICCV 2025 | Image / Text | `MC DF` | `LLM` | [📄 Paper](https://doi.org/10.1109/ICCV51701.2025.00229) · [arXiv](https://arxiv.org/abs/2503.10615) |
| 24 | **RoboSpatial** — RoboSpatial: Teaching Spatial Understanding to 2D and 3D Vision-Language Models for Robotics | CVPR 2025 | Image | `BI DF` | `Rule` | [📄 Paper](https://doi.org/10.1109/CVPR52734.2025.01470) · [arXiv](https://arxiv.org/abs/2411.16537) |
| 25 | **SeePhys** — SeePhys: Does Seeing Help Thinking? -- Benchmarking Vision-Based Physics Reasoning | NeurIPS (D&B) 2025 | Image / Text | `DF` | `Rule/LLM` | [📄 Paper](https://doi.org/10.52202/085713-3130) · [arXiv](https://arxiv.org/abs/2505.19099) |
| 26 | **SPACE** — Does Spatial Cognition Emerge in Frontier Models? | ICLR 2025 | Image | `MC` | `Rule` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/fb92196c6d2afe416528be19ba9963bc-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2410.06468) · [💻 Code](https://github.com/apple/ml-space-benchmark) |
| 27 | **SPAR-Bench** — From Flatland to Space: Teaching Vision-Language Models to Perceive and Reason in 3D | NeurIPS (D&B) 2025 | Image | `MC DF` | `Rule` | [📄 Paper](https://doi.org/10.52202/085713-5180) · [arXiv](https://arxiv.org/abs/2503.22976) |
| 28 | **VCog-Bench** — What is the Visual Cognition Gap between Humans and Multimodal LLMs? | COLM 2025 | Image | `MC` | `Rule` | [📄 Paper](https://proceedings.colm.cc/paper_files/paper/2025/hash/27b83ae9b43b0c9034599bcc94594147-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2406.10424) · [💻 Code](https://github.com/IrohXu/VCog-Bench) |
| 29 | **VideoEspresso** — VideoEspresso: A Large-Scale Chain-of-Thought Dataset for Fine-Grained Video Reasoning via Core Frame Selection | CVPR 2025 | Video / Text | `FREE` | `Rule/LLM` | [📄 Paper](https://doi.org/10.1109/CVPR52734.2025.02438) · [arXiv](https://arxiv.org/abs/2411.14794) · [💻 Code](https://github.com/hshjerry/VideoEspresso) |
| 30 | **VisNumBench** — VisNumBench: Evaluating Number Sense of Multimodal Large Language Models | ICCV 2025 | Image | `MC` | `Rule` | [📄 Paper](https://doi.org/10.1109/iccv51701.2025.00365) · [arXiv](https://arxiv.org/abs/2503.14939) |
| 31 | **VOILA** — VOILA: Evaluation of MLLMs For Perceptual Understanding and Analogical Reasoning | ICLR 2025 | Image | `DF FREE` | `Rule/LLM` | [📄 Paper](https://doi.org/10.13016/m2okcm-enuk) · [arXiv](https://arxiv.org/abs/2503.00043) |
| 32 | **VSI-Bench** — Thinking in Space: How Multimodal Large Language Models See, Remember, and Recall Spaces | CVPR 2025 | Video / Text | `MC DF` | `Rule` | [📄 Paper](https://doi.org/10.1109/CVPR52734.2025.00994) · [arXiv](https://arxiv.org/abs/2412.14171) |
| 33 | **We-Math** — We-Math: Does Your Large Multimodal Model Achieve Human-like Mathematical Reasoning? | ACL 2025 | Image / Text | `MC` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2025.acl-long.983) · [arXiv](https://arxiv.org/abs/2407.01284) · [💻 Code](https://github.com/We-Math/We-Math) |
| 34 | **WSI-Bench** — WSI-LLaVA: A Multimodal Large Language Model for Whole Slide Image | ICCV 2025 | Image | `BI MC` | `Rule` | [📄 Paper](https://doi.org/10.1109/ICCV51701.2025.02109) · [arXiv](https://arxiv.org/abs/2412.02141) |
| 35 | **CharXiv** — CharXiv: Charting Gaps in Realistic Chart Understanding in Multimodal LLMs | NeurIPS (D&B) 2024 | Image / Text | `DF` | `LLM` | [📄 Paper](https://doi.org/10.52202/079017-3609) · [arXiv](https://arxiv.org/abs/2406.18521) · [💻 Code](https://github.com/princeton-nlp/CharXiv) |
| 36 | **CMMU** — CMMU: A Benchmark for Chinese Multi-modal Multi-type Question Understanding and Reasoning | IJCAI 2024 | Image / Text | `MC DF` | `Rule/LLM` | [📄 Paper](https://doi.org/10.24963/ijcai.2024/92) · [arXiv](https://arxiv.org/abs/2401.14011) · [💻 Code](https://github.com/FlagOpen/CMMU) |
| 37 | **CompBench** — MLLM-CompBench: A Comparative Reasoning Benchmark for Multimodal LLMs | NeurIPS (D&B) 2024 | Image / Text | `MC` | `Rule` | [📄 Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/32923dff09f75cf1974c145764a523e2-Abstract-Datasets_and_Benchmarks_Track.html) · [arXiv](https://arxiv.org/abs/2407.16837) |
| 38 | **CRPE** — The All-Seeing Project V2: Towards General Relation Comprehension of the Open World | ECCV 2024 | Image | `MC` | `Rule` | [📄 Paper](https://doi.org/10.1007/978-3-031-73414-4_27) · [arXiv](https://arxiv.org/abs/2402.19474) · [💻 Code](https://github.com/OpenGVLab/all-seeing) |
| 39 | **M3CoT** — M$^3$CoT: A Novel Benchmark for Multi-Domain Multi-step Multi-modal Chain-of-Thought | ACL 2024 | Image / Text | `MC` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2024.acl-long.446) · [arXiv](https://arxiv.org/abs/2405.16473) |
| 40 | **MARVEL** — MARVEL: Multidimensional Abstraction and Reasoning through Visual Evaluation and Learning | NeurIPS (D&B) 2024 | Image | `BI MC DF` | `Rule` | [📄 Paper](https://doi.org/10.52202/079017-1477) · [arXiv](https://arxiv.org/abs/2404.13591) · [💻 Code](https://github.com/1171-jpg/MARVEL_AVR) |
| 41 | **MATH-Vision** — Measuring Multimodal Mathematical Reasoning with MATH-Vision Dataset | NeurIPS (D&B) 2024 | Image / Text | `MC DF` | `Rule` | [📄 Paper](https://doi.org/10.52202/079017-3014) · [arXiv](https://arxiv.org/abs/2402.14804) · [💻 Code](https://github.com/mathvision-cuhk/MATH-V) |
| 42 | **MathVerse** — MathVerse: Does Your Multi-modal LLM Truly See the Diagrams in Visual Math Problems? | ECCV 2024 | Image / Text | `MC DF` | `Rule/LLM` | [📄 Paper](https://doi.org/10.1007/978-3-031-73242-3_10) · [arXiv](https://arxiv.org/abs/2403.14624) · [💻 Code](https://github.com/ZrrSkywalker/MathVerse) |
| 43 | **OlympiadBench** — OlympiadBench: A Challenging Benchmark for Promoting AGI with Olympiad-Level Bilingual Multimodal Scientific Problems | ACL 2024 | Image / Text | `DF FREE` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2024.acl-long.211) · [arXiv](https://arxiv.org/abs/2402.14008) · [💻 Code](https://github.com/OpenBMB/OlympiadBench) |
| 44 | **ReXTime** — ReXTime: A Benchmark Suite for Reasoning-Across-Time in Videos | NeurIPS (D&B) 2024 | Video / Text | `MC DF` | `Rule` | [📄 Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/32683193e1d0e7a5795b073acecb3549-Abstract-Datasets_and_Benchmarks_Track.html) · [arXiv](https://arxiv.org/abs/2406.19392) · [💻 Code](https://github.com/ReXTime/ReXTime) |
| 45 | **SceMQA** — SceMQA: A Scientific College Entrance Level Multimodal Question Answering Benchmark | ACL 2024 | Image / Text | `BI MC DF` | `Rule/LLM` | [📄 Paper](https://doi.org/10.18653/v1/2024.acl-short.11) · [arXiv](https://arxiv.org/abs/2402.05138) · [💻 Code](https://github.com/SceMQA/SceMQA) |
| 46 | **SOK-Bench** — SOK-Bench: A Situated Video Reasoning Benchmark with Aligned Open-World Knowledge | CVPR 2024 | Video / Text | `MC FREE` | `Rule` | [📄 Paper](https://doi.org/10.1109/CVPR52733.2024.01271) · [arXiv](https://arxiv.org/abs/2405.09713) · [💻 Code](https://github.com/csbobby/SOK-Bench) |
| 47 | **SpatialRGPT-Bench** — SpatialRGPT: Grounded Spatial Reasoning in Vision-Language Models | NeurIPS 2024 | Image | `BI DF` | `Rule/LLM` | [📄 Paper](https://doi.org/10.52202/079017-4293) · [arXiv](https://arxiv.org/abs/2406.01584) |
| 48 | **SPIQA** — SPIQA: A Dataset for Multimodal Question Answering on Scientific Papers | NeurIPS (D&B) 2024 | Image / Text | `FREE` | `Rule/LLM` | [📄 Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/d74033a247989e8f6f3bf9e0c9629fb5-Abstract-Datasets_and_Benchmarks_Track.html) · [arXiv](https://arxiv.org/abs/2407.09413) · [💻 Code](https://github.com/google/spiqa) |
| 49 | **Visual CoT** — Visual CoT: Advancing Multi-Modal Language Models with a Comprehensive Dataset and Benchmark for Chain-of-Thought Reasoning | NeurIPS (D&B) 2024 | Image / Text | `DF FREE` | `Rule/LLM` | [📄 Paper](https://doi.org/10.52202/079017-0275) · [arXiv](https://arxiv.org/abs/2403.16999) · [💻 Code](https://github.com/deepcs233/Visual-CoT) |
| 50 | **VisualWebBench** — VisualWebBench: How Far Have Multimodal LLMs Evolved in Web Page Understanding and Grounding? | COLM 2024 | Image | `MC DF FREE` | `Rule` | [📄 Paper](https://openreview.net/forum?id=egVSgtJJAx) · [arXiv](https://arxiv.org/abs/2404.05955) · [💻 Code](https://github.com/VisualWebBench/VisualWebBench) |

### R2: Visually Grounded Reasoning (Grounded References) (9)

| # | Benchmark | Venue | Modality | Output | Eval | Links |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | **CaST-Bench** — CaST-Bench: Benchmarking Causal Chain-Grounded Spatio-Temporal Reasoning for Video Question Answering | CVPR 2026 | Video | `MC DF` | `Rule` | [📄 Paper](https://arxiv.org/abs/2605.23216) |
| 2 | **MultihopSpatial** — MultihopSpatial: Multi-hop Compositional Spatial Reasoning Benchmark for Vision-Language Model | ECCV 2026 | Image | `MC DF` | `Rule` | [📄 Paper](https://arxiv.org/abs/2603.18892) |
| 3 | **TreeBench** — Traceable Evidence Enhanced Visual Grounded Reasoning: Evaluation and Method | ICLR 2026 | Image / Text | `MC DF` | `Rule` | [📄 Paper](https://iclr.cc/virtual/2026/poster/10006404) · [arXiv](https://arxiv.org/abs/2507.07999) · [💻 Code](https://github.com/Haochen-Wang409/TreeVGR) |
| 4 | **Video-Holmes** — Video-Holmes: Can MLLM Think Like Holmes for Complex Video Reasoning? | ECCV 2026 | Video | `MC` | `Rule` | [📄 Paper](https://doi.org/10.1007/978-3-032-37531-5_30) · [arXiv](https://arxiv.org/abs/2505.21374) · [💻 Code](https://github.com/TencentARC/Video-Holmes) |
| 5 | **RefSpatial-Bench** — RoboRefer: Towards Spatial Referring with Reasoning in Vision-Language Models for Robotics | NeurIPS 2025 | Image / Text | `DF` | `Rule` | [📄 Paper](https://doi.org/10.52202/085713-0957) · [arXiv](https://arxiv.org/abs/2506.04308) |
| 6 | **XLRS-Bench** — XLRS-Bench: Could Your Multimodal LLMs Understand Extremely Large Ultra-High-Resolution Remote Sensing Imagery? | CVPR 2025 | Image / Text | `MC DF FREE` | `Rule` | [📄 Paper](https://doi.org/10.1109/CVPR52734.2025.01336) · [arXiv](https://arxiv.org/abs/2503.23771) |
| 7 | **ReasonVOS** — One Token to Seg Them All: Language Instructed Reasoning Segmentation in Videos | NeurIPS 2024 | Video | `DF` | `Rule` | [📄 Paper](https://doi.org/10.52202/079017-0219) · [arXiv](https://arxiv.org/abs/2409.19603) · [💻 Code](https://github.com/showlab/VideoLISA) |
| 8 | **ReVOS** — VISA: Reasoning Video Object Segmentation via Large Language Models | ECCV 2024 | Video | `DF` | `Rule` | [📄 Paper](https://doi.org/10.1007/978-3-031-72633-0_6) · [arXiv](https://arxiv.org/abs/2407.11325) · [💻 Code](https://github.com/cilinyan/VISA) |
| 9 | **ScanReason** — ScanReason: Empowering 3D Visual Grounding with Reasoning Capabilities | ECCV 2024 | 3D / Text | `DF FREE` | `Rule` | [📄 Paper](https://doi.org/10.1007/978-3-031-73242-3_9) · [arXiv](https://arxiv.org/abs/2407.01525) · [💻 Code](https://github.com/ZCMax/ScanReason) |

### R3: Chain-of-Thought & Process Reasoning (Solution Traces) (3)

| # | Benchmark | Venue | Modality | Output | Eval | Links |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | **MathCanvas-Bench** — MathCanvas: Intrinsic Visual Chain-of-Thought for Multimodal Mathematical Reasoning | ACL 2026 | Image / Text | `DF` | `LLM` | [📄 Paper](https://doi.org/10.18653/v1/2026.acl-long.1287) · [arXiv](https://arxiv.org/abs/2510.14958) |
| 2 | **MME-CoT** — MME-CoT: Benchmarking Chain-of-Thought in Large Multimodal Models for Reasoning Quality, Robustness, and Efficiency | ICML 2025 | Image / Text | `MC DF` | `Rule/LLM` | [📄 Paper](https://proceedings.mlr.press/v267/jiang25n.html) · [arXiv](https://arxiv.org/abs/2502.09621) |
| 3 | **VRC-Bench** — LlamaV-o1: Rethinking Step-by-step Visual Reasoning in LLMs | ACL Findings 2025 | Image / Text | `DF FREE` | `LLM` | [📄 Paper](https://doi.org/10.18653/v1/2025.findings-acl.1247) · [arXiv](https://arxiv.org/abs/2501.06186) |

### R4: Reflective Critique, Self-Improvement & Editing (Judgments & Updates) (11)

| # | Benchmark | Venue | Modality | Output | Eval | Links |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | **EditReward-Bench** — EditScore: Unlocking Online RL for Image Editing via High-Fidelity Reward Modeling | ICLR 2026 | Image / Text | `DF` | `Rule` | [📄 Paper](https://iclr.cc/virtual/2026/poster/10010712) · [arXiv](https://arxiv.org/abs/2509.23909) |
| 2 | **EditReward-Bench** — EditReward: A Human-Aligned Reward Model for Instruction-Guided Image Editing | ICLR 2026 | Image | `DF` | `Rule` | [📄 Paper](https://iclr.cc/virtual/2026/poster/10008306) · [arXiv](https://arxiv.org/abs/2509.26346) |
| 3 | **VisualProcessBench** — VisualPRM: An Effective Process Reward Model for Multimodal Reasoning | ICLR 2026 | Image | `BI` | `Rule` | [📄 Paper](https://arxiv.org/abs/2503.10291) |
| 4 | **MC-MKE** — MC-MKE: A Fine-Grained Multimodal Knowledge Editing Benchmark Emphasizing Modality Consistency | ACL Findings 2025 | Image / Text | `DF` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2025.findings-acl.896) · [arXiv](https://arxiv.org/abs/2406.13219) |
| 5 | **MMKE-Bench** — MMKE-Bench: A Multimodal Editing Benchmark for Diverse Visual Knowledge | ICLR 2025 | Image / Text | `DF` | `Rule` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/01fb6de3360f9e32862665580e2c5853-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2502.19870) |
| 6 | **ViCrit-Bench** — ViCrit: A Verifiable Reinforcement Learning Proxy Task for Visual Perception in VLMs | NeurIPS 2025 | Image | `DF` | `Rule` | [📄 Paper](https://arxiv.org/abs/2506.10128) |
| 7 | **VISCO** — VISCO: Benchmarking Fine-Grained Critique and Correction Towards Self-Improvement in Visual Reasoning | CVPR 2025 | Image | `BI FREE` | `Rule/LLM` | [📄 Paper](https://arxiv.org/abs/2412.02172) |
| 8 | **EvalQABench** — LOVA3: Learning to Visual Question Answering, Asking and Assessment | NeurIPS 2024 | Image / Text | `BI` | `Rule` | [📄 Paper](https://doi.org/10.52202/079017-3656) · [arXiv](https://arxiv.org/abs/2405.14974) · [💻 Code](https://github.com/showlab/LOVA3) |
| 9 | **MIKE** — MIKE: A New Benchmark for Fine-grained Multimodal Entity Knowledge Editing | ACL Findings 2024 | Image / Text | `BI DF FREE` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2024.findings-acl.298) · [arXiv](https://arxiv.org/abs/2402.14835) |
| 10 | **MLLM-as-a-Judge** — MLLM-as-a-Judge: Assessing Multimodal LLM-as-a-Judge with Vision-Language Benchmark | ICML 2024 | Image | `MC DF` | `Rule` | [📄 Paper](https://proceedings.mlr.press/v235/chen24h.html) · [arXiv](https://arxiv.org/abs/2402.04788) |
| 11 | **VLKEB** — VLKEB: A Large Vision-Language Model Knowledge Editing Benchmark | NeurIPS (D&B) 2024 | Image / Text | `DF` | `Rule` | [📄 Paper](https://doi.org/10.52202/079017-0294) · [arXiv](https://arxiv.org/abs/2403.07350) · [💻 Code](https://github.com/VLKEB/VLKEB) |

## Generation Benchmarks

Evaluates pure multimodal synthesis across constrained/creative verbal output, visual-to-code executable artifacts, and visual, interleaved, document, and spoken media. (**31 benchmarks**)

### G1: Instruction-Following & Creative Verbal Synthesis (5)

| # | Benchmark | Venue | Modality | Output | Eval | Links |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | **AssoCiAm** — AssoCiAm: A Benchmark for Evaluating Association Thinking while Circumventing Ambiguity | EMNLP 2025 | Image / Text | `T` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2025.emnlp-main.263) · [arXiv](https://arxiv.org/abs/2509.14171) |
| 2 | **GODBench** — GODBench: A Benchmark for Multimodal Large Language Models in Video Comment Art | ACL 2025 | Video | `T` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2025.acl-long.583) · [arXiv](https://arxiv.org/abs/2505.11436) · [💻 Code](https://github.com/stan-lei/GODBench-ACL2025) |
| 3 | **MIA-Bench** — MIA-Bench: Towards Better Instruction Following Evaluation of Multimodal LLMs | ICLR 2025 | Image / Text | `T` | `LLM` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/571082ea18d30060177dfcaf662ff0e5-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2407.01509) |
| 4 | **MM-IFEval** — MM-IFEngine: Towards Multimodal Instruction Following | ICCV 2025 | Image / Text | `T` | `Rule/LLM` | [📄 Paper](https://doi.org/10.1109/ICCV51701.2025.00110) · [arXiv](https://arxiv.org/abs/2504.07957) · [💻 Code](https://github.com/SYuan03/MM-IFEngine) |
| 5 | **CoIN** — CoIN: A Benchmark of Continual Instruction Tuning for Multimodel Large Language Models | NeurIPS (D&B) 2024 | Image / Text | `T` | `Rule/LLM` | [📄 Paper](https://doi.org/10.52202/079017-1844) · [arXiv](https://arxiv.org/abs/2403.08350) |

### G2: Visual-to-Code & Executable Artifact Generation (8)

| # | Benchmark | Venue | Modality | Output | Eval | Links |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| 0 | **IChart2Code** *(New)* — IChart2Code: Benchmarking Multimodal Large Language Models for Interactive Chart Code Generation | AAAI 2027 | Image / Text | `T` | `Rule/LLM` | [arXiv](https://arxiv.org/abs/2609.32413) |
| 0b | **DashArena** *(New)* — DashArena: Benchmarking LLMs on Interactive Analytic Dashboard Generation | AAAI 2027 | Image / Text | `T` | `Rule/LLM` | [arXiv](https://arxiv.org/abs/2608.10567) |
| 1 | **BlenderBench** — Vision-as-Inverse-Graphics Agent via Interleaved Multimodal Reasoning | ECCV 2026 | Image | `T` | `Rule/LLM` | [📄 Paper](https://doi.org/10.1007/978-3-032-37464-6_30) · [arXiv](https://arxiv.org/abs/2601.11109) |
| 2 | **ChartEdit** — ChartEdit: How Far Are MLLMs From Automating Chart Analysis? Evaluating MLLMs' Capability via Chart Editing | ACL Findings 2025 | Image / Text | `T` | `Rule/LLM/Human` | [📄 Paper](https://doi.org/10.18653/v1/2025.findings-acl.185) · [arXiv](https://arxiv.org/abs/2505.11935) · [💻 Code](https://github.com/xxlllz/ChartEdit) |
| 3 | **ChartMimic** — ChartMimic: Evaluating LMM's Cross-Modal Reasoning Capability via Chart-to-Code Generation | ICLR 2025 | Image | `T` | `Rule/LLM` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/42806406dd99e30c3796bc98b2670fa2-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2406.09961) |
| 4 | **Design2Code** — Design2Code: Benchmarking Multimodal Code Generation for Automated Front-End Engineering | NAACL 2025 | Image | `T` | `Human/Rule` | [📄 Paper](https://doi.org/10.18653/v1/2025.naacl-long.199) · [arXiv](https://arxiv.org/abs/2403.03163) |
| 5 | **OmniGIRL** — OmniGIRL: A Multilingual and Multimodal Benchmark for GitHub Issue Resolution | PACMSE 2025 | Image | `T` | `Rule` | [📄 Paper](https://doi.org/10.1145/3728871) · [arXiv](https://arxiv.org/abs/2505.04606) |
| 6 | **Plot2Code** — Plot2Code: A Comprehensive Benchmark for Evaluating Multi-modal Large Language Models in Code Generation from Scientific Plots | NAACL Findings 2025 | Image | `T` | `Rule/LLM` | [📄 Paper](https://doi.org/10.18653/v1/2025.findings-naacl.164) · [arXiv](https://arxiv.org/abs/2405.07990) · [💻 Code](https://github.com/TencentARC/Plot2Code) |
| 7 | **MMCode** — MMCode: Benchmarking Multimodal Large Language Models for Code Generation with Visually Rich Programming Problems | EMNLP Findings 2024 | Image / Text | `T` | `Rule` | [📄 Paper](https://arxiv.org/abs/2404.09486) |
| 8 | **Web2Code** — Web2Code: A Large-scale Webpage-to-Code Dataset and Evaluation Framework for Multimodal LLMs | NeurIPS (D&B) 2024 | Image / Text | `T` | `Rule/LLM` | [📄 Paper](https://doi.org/10.52202/079017-3560) · [arXiv](https://arxiv.org/abs/2406.20098) · [💻 Code](https://github.com/MBZUAI-LLM/web2code) |

### G3: Visual, Interleaved, Document & Spoken Media Generation (18)

| # | Benchmark | Venue | Modality | Output | Eval | Links |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| 0 | **WRBench** *(New)* — Current World Models Lack a Persistent State Core | AAAI 2027 | Video / Text | `I` | `Rule/LLM` | [arXiv](https://arxiv.org/abs/2606.20545) · [💻 Code](https://github.com/JinPLu/WRBench) |
| 0b | **ORIE-Bench (MorEdit)** *(New)* — Ordinally Referenced Image Editing: ORIE-Bench and the MorEdit Verification-Guided Agent | AAAI 2027 | Image / Text | `I` | `Rule/LLM` | [arXiv](https://arxiv.org/abs/2612.08699) · [📄 Page](https://xiaohaoyanglei.github.io/#pub-moredit) · [🤗 Data](https://huggingface.co/datasets/XIAOHAOYANG/MOREdit-e8-test-718-plus-m48) |
| 0c | **LongBanana** *(New)* — LongBanana: An Expert-Verified Benchmark for Long-Context Multi-Reference Image Synthesis | NeurIPS 2026 | Image / Text | `I` | `LLM` | [arXiv](https://arxiv.org/abs/2611.06856) · [📄 Page](https://www.long-banana.com/) · [💻 Code](https://github.com/TIGER-AI-Lab/LongBanana) · [🤗 Data](https://huggingface.co/datasets/Kwai-Kolors/LongBanana) |
| 1 | **Full-Duplex-Bench v1.5** — Full-Duplex-Bench v1.5: Evaluating Overlap Handling for Full-Duplex Speech Models | ICASSP 2026 | Audio | `A` | `Rule/LLM` | [📄 Paper](https://doi.org/10.1109/icassp55912.2026.11463576) · [arXiv](https://arxiv.org/abs/2507.23159) |
| 2 | **Full-Duplex-Bench-v2** — Full-Duplex-Bench-v2: A Multi-Turn Evaluation Framework for Duplex Dialogue Systems with an Automated Examiner | ACL 2026 | Audio | `A` | `LLM` | [📄 Paper](https://doi.org/10.18653/v1/2026.acl-short.4) · [arXiv](https://arxiv.org/abs/2510.07838) |
| 3 | **KnowGen** — Gen-Searcher: Reinforcing Agentic Search for Image Generation | NeurIPS 2026 | Text | `I` | `LLM` | [📄 Paper](https://neurips.cc/virtual/2026/poster/153355) · [arXiv](https://arxiv.org/abs/2603.28767) |
| 4 | **MMGR** — MMGR: Multi-Modal Generative Reasoning Benchmark and Evaluation | EMNLP 2026 | Image / Text | `I` | `Rule/LLM` | [📄 Paper](https://doi.org/10.18653/2026.emnlp-main.1166) · [arXiv](https://arxiv.org/abs/2512.14691) |
| 5 | **UEval** — UEval: A Benchmark for Unified Multimodal Generation | ECCV 2026 | Image / Text | `I+T` | `LLM` | [📄 Paper](https://doi.org/10.1007/978-3-032-37174-4_23) · [arXiv](https://arxiv.org/abs/2601.22155) |
| 6 | **Uni-MMMU** — Uni-MMMU: A Massive Multi-discipline Multimodal Unified Benchmark | ACL 2026 | Image / Text | `I+T` | `Rule/LLM` | [📄 Paper](https://doi.org/10.18653/v1/2026.acl-long.40) · [arXiv](https://arxiv.org/abs/2510.13759) |
| 7 | **UReason** — UReason: Benchmarking Reasoning-to-Generation Alignment in Unified Multimodal Models | EMNLP 2026 | Text | `I+T` | `Rule/LLM` | [📄 Paper](https://doi.org/10.18653/2026.emnlp-main.2519) · [arXiv](https://arxiv.org/abs/2602.08336) |
| 8 | **WISE** — WISE: World Knowledge-Informed Semantic Evaluation for Text-to-Image Generation | ICML 2026 | Text | `I` | `LLM` | [📄 Paper](https://icml.cc/virtual/2026/poster/62614) · [arXiv](https://arxiv.org/abs/2503.07265) · [💻 Code](https://github.com/PKU-YuanGroup/WISE) |
| 9 | **CoMM** — CoMM: A Coherent Interleaved Image-Text Dataset for Multimodal Understanding and Generation | CVPR 2025 | Image / Text | `I; T; I+T` | `Rule/LLM` | [📄 Paper](https://doi.org/10.1109/CVPR52734.2025.00756) · [arXiv](https://arxiv.org/abs/2406.10462) · [💻 Code](https://github.com/HKUST-LongGroup/CoMM) |
| 10 | **ImgEdit** — ImgEdit: A Unified Image Editing Dataset and Benchmark | NeurIPS (D&B) 2025 | Image / Text | `I` | `LLM` | [📄 Paper](https://doi.org/10.52202/085713-4387) · [arXiv](https://arxiv.org/abs/2505.20275) |
| 11 | **MRAMG-Bench** — MRAMG-Bench: A Comprehensive Benchmark for Advancing Multimodal Retrieval-Augmented Multimodal Generation | SIGIR 2025 | Image / Text | `I+T` | `Rule/LLM` | [📄 Paper](https://doi.org/10.1145/3726302.3730288) · [arXiv](https://arxiv.org/abs/2502.04176) · [💻 Code](https://github.com/MRAMG-Bench/MRAMG) |
| 12 | **Paper2Poster** — Paper2Poster: Towards Multimodal Poster Automation from Scientific Papers | NeurIPS (D&B) 2025 | Image / Text | `I+T` | `Rule/LLM` | [📄 Paper](https://doi.org/10.52202/085713-0530) · [arXiv](https://arxiv.org/abs/2505.21497) · [💻 Code](https://github.com/Paper2Poster/Paper2Poster) |
| 13 | **RISEBench** — Envisioning Beyond the Pixels: Benchmarking Reasoning-Informed Visual Editing | NeurIPS (D&B) 2025 | Image / Text | `I` | `Human/LLM` | [📄 Paper](https://doi.org/10.52202/085713-5791) · [arXiv](https://arxiv.org/abs/2504.02826) · [💻 Code](https://github.com/PhoenixZ810/RISEBench) |
| 14 | **T2V-CompBench** — T2V-CompBench: A Comprehensive Benchmark for Compositional Text-to-video Generation | CVPR 2025 | Text | `I` | `Rule/LLM` | [📄 Paper](https://doi.org/10.1109/cvpr52734.2025.00787) · [arXiv](https://arxiv.org/abs/2407.14505) |
| 15 | **Talking Turns** — Talking Turns: Benchmarking Audio Foundation Models on Turn-Taking Dynamics | ICLR 2025 | Audio | `T; A` | `Rule` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/82f68b38747c406672f7f9f6bab86775-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2503.01174) |
| 16 | **WorldScore** — WorldScore: A Unified Evaluation Benchmark for World Generation | ICCV 2025 | Image / Text | `I` | `Rule` | [📄 Paper](https://doi.org/10.1109/iccv51701.2025.02573) · [arXiv](https://arxiv.org/abs/2504.00983) |
| 17 | **ChronoMagic-Bench** — ChronoMagic-Bench: A Benchmark for Metamorphic Evaluation of Text-to-Time-lapse Video Generation | NeurIPS (D&B) 2024 | Text | `I` | `Rule/Human` | [📄 Paper](https://arxiv.org/abs/2406.18522) |
| 18 | **InterleavedBench** — Holistic Evaluation for Interleaved Text-and-Image Generation | EMNLP 2024 | Image / Text | `I+T` | `LLM/Human` | [📄 Paper](https://doi.org/10.18653/v1/2024.emnlp-main.1228) · [arXiv](https://arxiv.org/abs/2406.14643) |

## Trustworthiness & Safety Benchmarks

Evaluates hallucination and factual grounding, safety alignment/calibration/unlearning, adversarial robustness and spurious correlations, and judge/reward/guardrail auditing. (**48 benchmarks**)

### T1: Hallucination & Factual Grounding (18)

| # | Benchmark | Venue | Modality | Output | Eval | Links |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | **AV-ConfuseBench** — When Eyes and Ears Disagree: Can MLLMs Discern Audio-Visual Confusion? | AAAI 2026 | Video / Audio / Text | `T` | `Rule` | [📄 Paper](https://doi.org/10.1609/aaai.v40i14.38183) · [arXiv](https://arxiv.org/abs/2511.10059) · [💻 Code](https://github.com/rikeilong/AVConfusion) |
| 2 | **CrossCheck-Bench** — CrossCheck-Bench: Diagnosing Compositional Failures in Multimodal Conflict Resolution | AAAI 2026 | Image / Text | `T` | `Rule` | [📄 Paper](https://doi.org/10.1609/aaai.v40i31.39788) · [arXiv](https://arxiv.org/abs/2511.21717) |
| 3 | **AVHBench** — AVHBench: A Cross-Modal Hallucination Benchmark for Audio-Visual Large Language Models | ICLR 2025 | Video / Audio | `T` | `Rule` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/3cc685788a311fa35d8d41df93e288ca-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2410.18325) · [💻 Code](https://github.com/kaist-ami/AVHBench) |
| 4 | **MCR-BENCH** — When Audio and Text Disagree: Revealing Text Bias in Large Audio-Language Models | EMNLP 2025 | Audio / Text | `T` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2025.emnlp-main.246) · [arXiv](https://arxiv.org/abs/2508.15407) · [💻 Code](https://github.com/WangCheng0116/MCR-BENCH) |
| 5 | **MMECeption** — GenCeption: Evaluate Vision LLMs with Unlabeled Unimodal Data | Comput. Speech Lang. 2025 | Image | `T` | `Rule` | [📄 Paper](https://doi.org/10.1016/j.csl.2025.101785) · [arXiv](https://arxiv.org/abs/2402.14973) |
| 6 | **Reefknot** — Reefknot: A Comprehensive Benchmark for Relation Hallucination Evaluation, Analysis and Mitigation in Multimodal Large Language Models | ACL Findings 2025 | Image | `T` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2025.findings-acl.322) · [arXiv](https://arxiv.org/abs/2408.09429) |
| 7 | **RH-Bench** — More Thinking, Less Seeing? Assessing Amplified Hallucination in Multimodal Reasoning Models | NeurIPS 2025 | Image / Text | `T` | `Rule/LLM` | [📄 Paper](https://doi.org/10.52202/085713-2777) · [arXiv](https://arxiv.org/abs/2505.21523) |
| 8 | **SimpleVQA** — SimpleVQA: Multimodal Factuality Evaluation for Multimodal Large Language Models | ICCV 2025 | Image / Text | `T` | `LLM` | [📄 Paper](https://doi.org/10.1109/ICCV51701.2025.00441) · [arXiv](https://arxiv.org/abs/2502.13059) |
| 9 | **VidHalluc** — VidHalluc: Evaluating Temporal Hallucinations in Multimodal Large Language Models for Video Understanding | CVPR 2025 | Video | `T` | `Rule` | [📄 Paper](https://doi.org/10.1109/CVPR52734.2025.01281) · [arXiv](https://arxiv.org/abs/2412.03735) |
| 10 | **AutoHallusion** — AutoHallusion: Automatic Generation of Hallucination Benchmarks for Vision-Language Models | EMNLP Findings 2024 | Image / Text | `T` | `LLM` | [📄 Paper](https://doi.org/10.18653/v1/2024.findings-emnlp.493) · [arXiv](https://arxiv.org/abs/2406.10900) · [💻 Code](https://github.com/wuxiyang1996/AutoHallusion) |
| 11 | **BEAF** — BEAF: Observing BEfore-AFter Changes to Evaluate Hallucination in Vision-Language Models | ECCV 2024 | Image / Text | `T` | `Rule` | [📄 Paper](https://doi.org/10.1007/978-3-031-73247-8_14) · [arXiv](https://arxiv.org/abs/2407.13442) · [💻 Code](https://github.com/postech-ami/BEAF?tab=readme-ov-file) |
| 12 | **Hallu-PI** — Hallu-PI: Evaluating Hallucination in Multi-modal Large Language Models within Perturbed Inputs | ACM MM 2024 | Image | `T` | `Rule` | [📄 Paper](https://doi.org/10.1145/3664647.3681251) · [arXiv](https://arxiv.org/abs/2408.01355) · [💻 Code](https://github.com/NJUNLP/Hallu-PI) |
| 13 | **HaloQuest** — HaloQuest: A Visual Hallucination Dataset for Advancing Multimodal Reasoning | ECCV 2024 | Image / Text | `T` | `Human/LLM` | [📄 Paper](https://doi.org/10.1007/978-3-031-72980-5_17) · [arXiv](https://arxiv.org/abs/2407.15680) · [💻 Code](https://github.com/google/haloquest) |
| 14 | **MRHal-Bench** — Automated Multi-level Preference for MLLMs | NeurIPS 2024 | Image | `T` | `LLM` | [📄 Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/2e3073cb65608aa887bb945c382e687f-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2405.11165) · [💻 Code](https://github.com/takomc/amp) |
| 15 | **ROPE** — Multi-Object Hallucination in Vision-Language Models | NeurIPS 2024 | Image / Text | `T` | `Rule` | [📄 Paper](https://doi.org/10.52202/079017-1409) · [arXiv](https://arxiv.org/abs/2407.06192) · [💻 Code](https://github.com/sled-group/moh) |
| 16 | **THRONE** — THRONE: An Object-Based Hallucination Benchmark for the Free-Form Generations of Large Vision-Language Models | CVPR 2024 | Image | `T` | `LLM` | [📄 Paper](https://doi.org/10.1109/CVPR52733.2024.02571) · [arXiv](https://arxiv.org/abs/2405.05256) · [💻 Code](https://github.com/amazon-science/THRONE) |
| 17 | **VHTest** — Visual Hallucinations of Multi-modal Large Language Models | ACL Findings 2024 | Image | `T` | `Human/Rule` | [📄 Paper](https://doi.org/10.18653/v1/2024.findings-acl.573) · [arXiv](https://arxiv.org/abs/2402.14683) · [💻 Code](https://github.com/wenhuang2000/VHTest) |
| 18 | **VQAv2-IDK** — Visually Dehallucinative Instruction Generation | ICASSP 2024 | Image / Text | `T` | `Rule` | [📄 Paper](https://doi.org/10.1109/ICASSP48485.2024.10446658) · [arXiv](https://arxiv.org/abs/2402.08348) |

### T2: Safety Alignment, Calibration & Unlearning (14)

| # | Benchmark | Venue | Modality | Output | Eval | Links |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| 0 | **AV-SafetyBench** *(New)* — AV-SafetyBench: A Safety Benchmark for Text-to-Audio-Video Generation | AAAI 2027 | Text / Video / Audio | `AV` | `LLM/Human` | [arXiv](https://arxiv.org/abs/2609.06991) |
| 1 | **MMA-SafetyBench** — MMA-SafetyBench: A Benchmark for Multimodal Agent Safety Evaluation | NeurIPS (D&B) 2026 | Image / Video / Text | `T` | `Rule/LLM` | [📄 Paper](https://arxiv.org/abs/2610.19384) |
| 2 | **MoHoBench** — MoHoBench: Assessing Honesty of Multimodal Large Language Models via Unanswerable Visual Questions | AAAI 2026 | Image | `T` | `Rule/LLM` | [📄 Paper](https://doi.org/10.1609/aaai.v40i34.40159) · [arXiv](https://arxiv.org/abs/2507.21503) · [💻 Code](https://github.com/yanxuzhu/MoHoBench) |
| 3 | **SafeBench** — SafeBench: A Safety Evaluation Framework for Multimodal Large Language Models | IJCV 2026 | Image | `T` | `LLM` | [📄 Paper](https://doi.org/10.1007/s11263-025-02613-1) · [arXiv](https://arxiv.org/abs/2410.18927) |
| 4 | **VSysBench** — Compliance, Capability, and Conflict: Benchmarking Multimodal LLMs under System Messages | EMNLP Findings 2026 | Image / Text | `T` | `Rule/LLM` | [📄 Paper](https://doi.org/10.18653/2026.findings-emnlp.1738) · [arXiv](https://arxiv.org/abs/2608.19207) |
| 5 | **MLLMU-Bench** — Protecting Privacy in Multimodal Large Language Models with MLLMU-Bench | NAACL 2025 | Image | `T` | `Rule/LLM` | [📄 Paper](https://doi.org/10.18653/v1/2025.naacl-long.207) · [arXiv](https://arxiv.org/abs/2410.22108) |
| 6 | **MOSSBench** — MOSSBench: Is Your Multimodal Language Model Oversensitive to Safe Queries? | ICLR 2025 | Image / Text | `T` | `Rule/LLM` | [📄 Paper](https://arxiv.org/abs/2406.17806) |
| 7 | **SPA-VL** — SPA-VL: A Comprehensive Safety Preference Alignment Dataset for Vision Language Model | CVPR 2025 | Image / Text | `T` | `LLM` | [📄 Paper](https://doi.org/10.1109/cvpr52734.2025.01850) · [arXiv](https://arxiv.org/abs/2406.12030) |
| 8 | **Video-SafetyBench** — Video-SafetyBench: A Benchmark for Safety Evaluation of Video LVLMs | NeurIPS (D&B) 2025 | Video | `T` | `Rule/LLM/Human` | [📄 Paper](https://doi.org/10.52202/085713-4587) · [arXiv](https://arxiv.org/abs/2505.11842) |
| 9 | **JUS** — Overconfidence is Key: Verbalized Uncertainty Evaluation in Large Language and Vision-Language Models | TrustNLP 2024 | Image | `T` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2024.trustnlp-1.13) · [arXiv](https://arxiv.org/abs/2405.02917) |
| 10 | **MLLMGuard** — MLLMGuard: A Multi-dimensional Safety Evaluation Suite for Multimodal Large Language Models | NeurIPS (D&B) 2024 | Image | `T` | `Human/LLM` | [📄 Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/0d9dcd4ebef57f1839d871fe7d891e91-Abstract-Datasets_and_Benchmarks_Track.html) · [arXiv](https://arxiv.org/abs/2406.07594) · [💻 Code](https://github.com/Carol-gutianle/MLLMGuard) |
| 11 | **MMUBench** — Single Image Unlearning: Efficient Machine Unlearning in Multimodal Large Language Models | NeurIPS 2024 | Image | `FREE` | `Rule/LLM` | [📄 Paper](https://doi.org/10.52202/079017-1116) · [arXiv](https://arxiv.org/abs/2405.12523) |
| 12 | **MultiTrust** — MultiTrust: A Comprehensive Benchmark Towards Trustworthy Multimodal Large Language Models | NeurIPS (D&B) 2024 | Image | `T` | `Rule/LLM` | [📄 Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/586640cda3db2dc77349013dcefee456-Abstract-Datasets_and_Benchmarks_Track.html) · [arXiv](https://arxiv.org/abs/2406.07057) |
| 13 | **RTVLM** — Red Teaming Visual Language Models | ACL Findings 2024 | Image | `T` | `Human/LLM` | [📄 Paper](https://doi.org/10.18653/v1/2024.findings-acl.198) · [arXiv](https://arxiv.org/abs/2401.12915) |
| 14 | **VLGuard** — Safety Fine-Tuning at (Almost) No Cost: A Baseline for Vision Large Language Models | ICML 2024 | Image / Text | `T` | `Rule/LLM` | [📄 Paper](https://arxiv.org/abs/2402.02207) |

### T3: Adversarial Robustness & Spurious Correlations (6)

| # | Benchmark | Venue | Modality | Output | Eval | Links |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| 0 | **S³E** *(New)* — Latent Semantic Stress in Behaviorally Correct Vision-Language Decisions | AAAI 2027 | Image / Text | `T` | `Rule` | [arXiv](https://arxiv.org/abs/2612.01531) |
| 1 | **MM-SpuBench** — MM-SpuBench: Towards Better Understanding of Spurious Biases in Multimodal LLMs | KDD 2026 | Image / Text | `T` | `Rule` | [📄 Paper](https://doi.org/10.1145/3770854.3785678) · [arXiv](https://arxiv.org/abs/2406.17126) |
| 2 | **AesBiasBench** — AesBiasBench: Evaluating Bias and Alignment in Multimodal Language Models for Personalized Image Aesthetic Assessment | EMNLP 2025 | Image | `T` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2025.emnlp-main.386) · [arXiv](https://arxiv.org/abs/2509.11620) |
| 3 | **Jailbreak-AudioBench** — Jailbreak-AudioBench: In-Depth Evaluation and Analysis of Jailbreak Threats for Large Audio Language Models | NeurIPS (D&B) 2025 | Audio | `T` | `LLM` | [📄 Paper](https://doi.org/10.52202/085713-0361) · [arXiv](https://arxiv.org/abs/2501.13772) |
| 4 | **MMR** — Unveiling the Ignorance of MLLMs: Seeing Clearly, Answering Incorrectly | CVPR 2025 | Image / Text | `T` | `Rule` | [📄 Paper](https://doi.org/10.1109/CVPR52734.2025.00849) · [arXiv](https://arxiv.org/abs/2406.10638) |
| 5 | **CorrelationQA** — The Instinctive Bias: Spurious Images lead to Illusion in MLLMs | EMNLP 2024 | Image / Text | `T` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2024.emnlp-main.904) · [arXiv](https://arxiv.org/abs/2402.03757) · [💻 Code](https://github.com/MasaiahHan/CorrelationQA) |
| 6 | **JailBreakV-28K** — JailBreakV: A Benchmark for Assessing the Robustness of MultiModal Large Language Models against Jailbreak Attacks | COLM 2024 | Image / Text | `T` | `LLM` | [📄 Paper](https://openreview.net/forum?id=GC4mXVfquq) · [arXiv](https://arxiv.org/abs/2404.03027) |

### T4: Judge, Reward & Guardrail Auditing (Companion Diagnostics) (10)

| # | Benchmark | Venue | Modality | Output | Eval | Links |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | **AgentSafe** — AGENTSAFE: Benchmarking the Safety of Embodied Agents on Hazardous Instructions | CVPR 2026 | NR | `T` | `Rule/LLM` | [📄 Paper](https://cvpr.thecvf.com/virtual/2026/poster/36429) · [arXiv](https://arxiv.org/abs/2506.14697) |
| 2 | **MM-JudgeBias** — MM-JudgeBias: A Benchmark for Evaluating Compositional Biases in MLLM-as-a-Judge | ACL 2026 | Image / Text | `T` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2026.acl-long.1162) · [arXiv](https://arxiv.org/abs/2604.18164) |
| 3 | **SHEEP** — Can Humans Dream of Electric Sheep? Human-Written Samples for Fine-Grained Vision-and-Language Hallucination Benchmarking | EMNLP 2026 | Image | `T` | `Rule` | [📄 Paper](https://doi.org/10.18653/2026.emnlp-main.1318) · [arXiv](https://arxiv.org/abs/2608.01021) |
| 4 | **LOKI** — LOKI: A Comprehensive Synthetic Data Detection Benchmark using Large Multimodal Models | ICLR 2025 | Image / Video / Audio | `T` | `Rule/LLM` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/afd6374c7f2839cba22f537f15f4f760-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2410.09732) |
| 5 | **MM-RLHF** — MM-RLHF: The Next Step Forward in Multimodal LLM Alignment | ICML 2025 | Image / Video / Text | `T` | `Rule/LLM` | [📄 Paper](https://arxiv.org/abs/2502.10391) |
| 6 | **MMFakeBench** — MMFakeBench: A Mixed-Source Multimodal Misinformation Detection Benchmark for LVLMs | ICLR 2025 | Image / Text | `T` | `Rule` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/d6c53fe062716387ff0df73cc53de60c-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2406.08772) |
| 7 | **MMSafeAware** — Can't See the Forest for the Trees: Benchmarking Multimodal Safety Awareness for Multimodal LLMs | ACL 2025 | Image | `T` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2025.acl-long.832) · [arXiv](https://arxiv.org/abs/2502.11184) |
| 8 | **SHIELD** — SHIELD: An Evaluation Benchmark for Face Spoofing and Forgery Detection with Multimodal Large Language Models | Visual Intelligence 2025 | Image | `T` | `Rule` | [📄 Paper](https://doi.org/10.1007/s44267-025-00079-w) · [arXiv](https://arxiv.org/abs/2402.04178) · [💻 Code](https://github.com/laiyingxin2/SHIELD) |
| 9 | **VL-RewardBench** — VL-RewardBench: A Challenging Benchmark for Vision-Language Generative Reward Models | CVPR 2025 | Image | `T` | `Rule` | [📄 Paper](https://doi.org/10.1109/CVPR52734.2025.02296) · [arXiv](https://arxiv.org/abs/2411.17451) |
| 10 | **MHaluBench** — Unified Hallucination Detection for Multimodal Large Language Models | ACL 2024 | Image | `T` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2024.acl-long.178) · [arXiv](https://arxiv.org/abs/2402.03190) · [💻 Code](https://github.com/OpenKG-ORG/EasyDetect) |

## Application Benchmarks

Evaluates deployment-oriented suites across Regime I interactive GUI and embodied agents (A1–A2) and Regime II knowledge-intensive specialist verticals (A3–A7). (**99 benchmarks**)

### A1: Regime I — Digital Interaction, GUI & Games (19)

| # | Benchmark | Venue | Modality | Output | Eval | Links |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | **AgentVidBench** — AgentVidBench: A Multi-Hop Video Question Answering Benchmark for Evaluating MLLM Agents | NeurIPS 2026 | Video | `DF FREE` | `Rule/LLM` | [📄 Paper](https://arxiv.org/abs/2609.21386) |
| 2 | **BrowseComp-VL** — WebWatcher: Breaking New Frontiers of Vision-Language Deep Research Agent | ICLR 2026 | Image / Text | `DF` | `LLM` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/63ca1cca58101545e937302be7050098-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2508.05748) |
| 3 | **RealX-Bench** — DeepEyesV2: Toward Agentic Multimodal Model | ICLR 2026 | Image / Text | `DF` | `Rule` | [📄 Paper](https://openreview.net/forum?id=yDKawwfJ5O) · [arXiv](https://arxiv.org/abs/2511.05271) |
| 4 | **AgentNetBench** — OpenCUA: Open Foundations for Computer-Use Agents | NeurIPS 2025 | Image | `DF` | `Rule` | [📄 Paper](https://doi.org/10.52202/085713-4669) · [arXiv](https://arxiv.org/abs/2508.09123) |
| 5 | **AndroidWorld** — AndroidWorld: A Dynamic Benchmarking Environment for Autonomous Agents | ICLR 2025 | Image | `DF` | `Rule` | [📄 Paper](https://openreview.net/forum?id=il5yUQsrjC) · [arXiv](https://arxiv.org/abs/2405.14573) |
| 6 | **BALROG** — BALROG: Benchmarking Agentic LLM and VLM Reasoning On Games | ICLR 2025 | NR | `DF` | `Rule` | [📄 Paper](https://openreview.net/forum?id=fp6t3F669F) · [arXiv](https://arxiv.org/abs/2411.13543) |
| 7 | **CRAB** — CRAB: Cross-environment Agent Benchmark for Multimodal Language Model Agents | ACL Findings 2025 | Image | `DF` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2025.findings-acl.1113) · [arXiv](https://arxiv.org/abs/2407.01511) · [💻 Code](https://github.com/camel-ai/crab) |
| 8 | **Mind2Web 2** — Mind2Web 2: Evaluating Agentic Search with Agent-as-a-Judge | NeurIPS (D&B) 2025 | Text | `FREE` | `LLM` | [📄 Paper](https://neurips.cc/virtual/2025/poster/121798) · [arXiv](https://arxiv.org/abs/2506.21506) |
| 9 | **MMInA** — MMInA: Benchmarking Multihop Multimodal Internet Agents | ACL Findings 2025 | Image / Text | `DF` | `Rule/LLM` | [📄 Paper](https://doi.org/10.18653/v1/2025.findings-acl.703) · [arXiv](https://arxiv.org/abs/2404.09992) |
| 10 | **ScreenSpot-Pro** — ScreenSpot-Pro: GUI Grounding for Professional High-Resolution Computer Use | ACM MM 2025 | Image | `DF` | `Rule` | [📄 Paper](https://doi.org/10.1145/3746027.3755688) · [arXiv](https://arxiv.org/abs/2504.07981) |
| 11 | **VideoGameQA-Bench** — VideoGameQA-Bench: Evaluating Vision-Language Models for Video Game Quality Assurance | NeurIPS (D&B) 2025 | Image / Video | `BI DF FREE` | `Rule/LLM` | [📄 Paper](https://doi.org/10.52202/085713-4990) · [arXiv](https://arxiv.org/abs/2505.15952) |
| 12 | **WASP** — WASP: Benchmarking Web Agent Security Against Prompt Injection Attacks | NeurIPS (D&B) 2025 | NR | `DF` | `Rule/LLM` | [📄 Paper](https://doi.org/10.52202/085713-0666) · [arXiv](https://arxiv.org/abs/2504.18575) |
| 13 | **Ferret-UI** — Ferret-UI: Grounded Mobile UI Understanding with Multimodal LLMs | ECCV 2024 | Image | `DF FREE` | `Rule` | [📄 Paper](https://doi.org/10.1007/978-3-031-73039-9_14) · [arXiv](https://arxiv.org/abs/2404.05719) |
| 14 | **OSWorld** — OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments | NeurIPS (D&B) 2024 | Image | `DF` | `Rule` | [📄 Paper](https://doi.org/10.52202/079017-1650) · [arXiv](https://arxiv.org/abs/2404.07972) |
| 15 | **ScreenPR** — Read Anywhere Pointed: Layout-aware GUI Screen Reading with Tree-of-Lens Grounding | EMNLP 2024 | Image | `FREE` | `Human/Rule/LLM` | [📄 Paper](https://doi.org/10.18653/v1/2024.emnlp-main.533) · [arXiv](https://arxiv.org/abs/2406.19263) |
| 16 | **ScreenSpot** — SeeClick: Harnessing GUI Grounding for Advanced Visual GUI Agents | ACL 2024 | Image | `DF` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2024.acl-long.505) · [arXiv](https://arxiv.org/abs/2401.10935) · [💻 Code](https://github.com/njucckevin/SeeClick) |
| 17 | **VisualWebArena** — VisualWebArena: Evaluating Multimodal Agents on Realistic Visual Web Tasks | ACL 2024 | Image | `DF` | `Rule/LLM` | [📄 Paper](https://doi.org/10.18653/v1/2024.acl-long.50) · [arXiv](https://arxiv.org/abs/2401.13649) · [💻 Code](https://github.com/web-arena-x/visualwebarena) |
| 18 | **WebVoyager** — WebVoyager: Building an End-to-End Web Agent with Large Multimodal Models | ACL 2024 | Image | `DF` | `Human/LLM` | [📄 Paper](https://doi.org/10.18653/v1/2024.acl-long.371) · [arXiv](https://arxiv.org/abs/2401.13919) |
| 19 | **WorkArena** — WorkArena: How Capable Are Web Agents at Solving Common Knowledge Work Tasks? | ICML 2024 | NR | `DF` | `Rule` | [📄 Paper](https://icml.cc/virtual/2024/poster/34722) · [arXiv](https://arxiv.org/abs/2403.07718) |

### A2: Regime I — Embodied AI & Autonomous Driving (37)

| # | Benchmark | Venue | Modality | Output | Eval | Links |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | **DOM benchmark** — DynamicVLA: A Vision-Language-Action Model for Dynamic Object Manipulation | NeurIPS 2026 | NR | `DF` | `Rule` | [📄 Paper](https://neurips.cc/virtual/2026/poster/156061) · [arXiv](https://arxiv.org/abs/2601.22153) |
| 2 | **DOMINO** — Towards Generalizable Robotic Manipulation in Dynamic Environments | ECCV 2026 | NR | `DF` | `Rule` | [📄 Paper](https://doi.org/10.1007/978-3-032-37592-6_18) · [arXiv](https://arxiv.org/abs/2603.15620) · [💻 Code](https://github.com/H-EmbodVis/DOMINO) |
| 3 | **IS-Bench** — IS-Bench: Evaluating Interactive Safety of VLM-Driven Embodied Agents in Daily Household Tasks | AAAI 2026 | NR | `DF` | `Rule/LLM` | [📄 Paper](https://doi.org/10.1609/aaai.v40i42.40880) · [arXiv](https://arxiv.org/abs/2506.16402) · [💻 Code](https://github.com/AI45Lab/IS-Bench) |
| 4 | **LIBERO-CF** — When Vision Overrides Language: Evaluating and Mitigating Counterfactual Failures in VLAs | CoRL 2026 | NR | `DF` | `Rule` | [📄 Paper](https://openreview.net/forum?id=HmdwOezjlQ) · [arXiv](https://arxiv.org/abs/2602.17659) |
| 5 | **LIBERO-Safety** — LIBERO-Safety: A Comprehensive Benchmark for Physical and Semantic Safety in Vision-Language-Action Models | ECCV 2026 | NR | `DF` | `Rule` | [📄 Paper](https://doi.org/10.1007/978-3-032-37627-5_28) · [arXiv](https://arxiv.org/abs/2606.23686) |
| 6 | **PolaRiS** — PolaRiS: Scalable Real-to-Sim Evaluations for Generalist Robot Policies | RSS 2026 | Image | `DF` | `Rule` | [📄 Paper](https://doi.org/10.15607/rss.2026.xxii.062) · [arXiv](https://arxiv.org/abs/2512.16881) |
| 7 | **RoboCasa365** — RoboCasa365: A Large-Scale Simulation Framework for Training and Benchmarking Generalist Robots | ICLR 2026 | NR | `DF` | `Rule` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a05003fdb1e9562ab0c0a9719ea4de10-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2603.04356) |
| 8 | **RoboInter-VQA** — RoboInter: A Holistic Intermediate Representation Suite Towards Robotic Manipulation | ICLR 2026 | Video / Text | `BI MC DF FREE` | `Rule` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b81d83165e3145a2e7d33bb5e33ea913-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2602.09973) |
| 9 | **RoboLab** — RoboLab: A High-Fidelity Simulation Benchmark for Analysis of Task Generalist Policies | RSS 2026 | NR | `DF` | `Rule` | [📄 Paper](https://doi.org/10.15607/rss.2026.xxii.096) · [arXiv](https://arxiv.org/abs/2604.09860) |
| 10 | **RoboMME** — RoboMME: Benchmarking and Understanding Memory for Robotic Generalist Policies | ICML 2026 | Image | `DF` | `Rule` | [📄 Paper](https://icml.cc/virtual/2026/poster/65933) · [arXiv](https://arxiv.org/abs/2603.04639) |
| 11 | **RoboTwin 2.0** — RoboTwin 2.0: A Scalable Data Generator and Benchmark with Strong Domain Randomization for Robust Bimanual Robotic Manipulation | ICML 2026 | Image / Text | `DF` | `Rule` | [📄 Paper](https://icml.cc/virtual/2026/poster/62192) · [arXiv](https://arxiv.org/abs/2506.18088) · [💻 Code](https://github.com/robotwin-Platform/robotwin) |
| 12 | **Theory of Space** — Theory of Space: Can Foundation Models Construct Spatial Beliefs through Active Exploration? | ICLR 2026 | Image / Text | `DF` | `Rule` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/dd9c5ce8803e1898d438e636fbae0236-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2602.07055) |
| 13 | **VABench** — From Seeing to Doing: Bridging Reasoning and Decision for Robotic Manipulation | ICLR 2026 | Image | `DF` | `Rule/LLM` | [📄 Paper](https://iclr.cc/virtual/2026/poster/10006516) · [arXiv](https://arxiv.org/abs/2505.08548) |
| 14 | **VLA-Arena** — VLA-Arena: An Open-Source Framework for Benchmarking Vision-Language-Action Models | ICML 2026 | NR | `DF` | `Rule` | [📄 Paper](https://proceedings.mlr.press/v306/zhang26cp.html) · [arXiv](https://arxiv.org/abs/2512.22539) |
| 15 | **VLA-REPLICA** — VLA-REPLICA: A Low-Cost, Reproducible Benchmark for Real-World Evaluation of Vision-Language-Action Models | NeurIPS (D&B) 2026 | Image | `DF` | `Rule` | [📄 Paper](https://arxiv.org/abs/2605.20774) |
| 16 | **WorldGym** — WorldGym: World Model as An Environment for Policy Evaluation | ICLR 2026 | Image | `DF` | `LLM` | [📄 Paper](https://iclr.cc/virtual/2026/poster/10008029) · [arXiv](https://arxiv.org/abs/2506.00613) |
| 17 | **DriveBench** — Are VLMs Ready for Autonomous Driving? An Empirical Study from the Reliability, Data, and Metric Perspectives | ICCV 2025 | Image / Text | `MC FREE` | `Rule/LLM` | [📄 Paper](https://doi.org/10.1109/ICCV51701.2025.00621) · [arXiv](https://arxiv.org/abs/2501.04003) |
| 18 | **DriveQA** — DriveQA: Passing the Driving Knowledge Test | ICCV 2025 | Image / Text | `MC` | `Rule` | [📄 Paper](https://arxiv.org/abs/2508.21824) |
| 19 | **EmbodiedBench** — EmbodiedBench: Comprehensive Benchmarking Multi-modal Large Language Models for Vision-Driven Embodied Agents | ICML 2025 | Image | `DF` | `Rule` | [📄 Paper](https://openreview.net/forum?id=q5kPiEPbz3) · [arXiv](https://arxiv.org/abs/2502.09560) |
| 20 | **Impromptu VLA** — Impromptu VLA: Open Weights and Open Data for Driving Vision-Language-Action Models | NeurIPS (D&B) 2025 | Video / Text | `DF` | `Rule` | [📄 Paper](https://doi.org/10.52202/085713-2557) · [arXiv](https://arxiv.org/abs/2505.23757) · [💻 Code](https://github.com/ahydchh/Impromptu-VLA) |
| 21 | **InstructPart** — InstructPart: Task-Oriented Part Segmentation with Instruction Reasoning | ACL 2025 | Image | `DF` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2025.acl-long.1179) · [arXiv](https://arxiv.org/abs/2505.18291) |
| 22 | **InterVLA** — Perceiving and Acting in First-Person: A Dataset and Benchmark for Egocentric Human-Object-Human Interactions | ICCV 2025 | Video / Text | `DF` | `Rule` | [📄 Paper](https://doi.org/10.1109/ICCV51701.2025.01165) · [arXiv](https://arxiv.org/abs/2508.04681) |
| 23 | **IRef-VLA** — IRef-VLA: A Benchmark for Interactive Referential Grounding with Imperfect Language in 3D Scenes | ICRA 2025 | NR | `DF FREE` | `Rule` | [📄 Paper](https://doi.org/10.1109/ICRA55743.2025.11127464) · [arXiv](https://arxiv.org/abs/2503.17406) · [💻 Code](https://github.com/HaochenZ11/IRef-VLA) |
| 24 | **L-CALVIN** — Long-VLA: Unleashing Long-Horizon Capability of Vision Language Action Model for Robot Manipulation | CoRL 2025 | NR | `DF` | `Rule` | [📄 Paper](https://long-vla.github.io/) · [arXiv](https://arxiv.org/abs/2508.19958) |
| 25 | **LHPR-VLN** — Towards Long-Horizon Vision-Language Navigation: Platform, Benchmark and Method | CVPR 2025 | NR | `DF` | `Rule` | [📄 Paper](https://doi.org/10.1109/CVPR52734.2025.01128) · [arXiv](https://arxiv.org/abs/2412.09082) |
| 26 | **MineAnyBuild** — MineAnyBuild: Benchmarking Spatial Planning for Open-world AI Agents | NeurIPS (D&B) 2025 | NR | `MC DF FREE` | `Rule/LLM` | [📄 Paper](https://openreview.net/forum?id=UlwaJPzLs2) · [arXiv](https://arxiv.org/abs/2505.20148) |
| 27 | **MV-Bench** — 4D-VLA: Spatiotemporal Vision-Language-Action Pretraining with Cross-Scene Calibration | NeurIPS 2025 | Image | `DF` | `Rule` | [📄 Paper](https://doi.org/10.52202/085713-1139) · [arXiv](https://arxiv.org/abs/2506.22242) |
| 28 | **OmniDrive** — OmniDrive: A Holistic Vision-Language Dataset for Autonomous Driving with Counterfactual Reasoning | CVPR 2025 | Text | `DF FREE` | `Rule` | [📄 Paper](https://doi.org/10.1109/CVPR52734.2025.02090) · [arXiv](https://arxiv.org/abs/2405.01533) |
| 29 | **RL4VLA** — What Can RL Bring to VLA Generalization? An Empirical Study | NeurIPS 2025 | NR | `DF` | `Rule` | [📄 Paper](https://doi.org/10.52202/085713-3248) · [arXiv](https://arxiv.org/abs/2505.19789) |
| 30 | **RoboTwin** — RoboTwin: Dual-Arm Robot Benchmark with Generative Digital Twins | CVPR 2025 | Image / 3D | `DF` | `Rule` | [📄 Paper](https://doi.org/10.1109/cvpr52734.2025.02575) · [arXiv](https://arxiv.org/abs/2504.13059) |
| 31 | **UAV-Need-Help** — Towards Realistic UAV Vision-Language Navigation: Platform, Benchmark, and Methodology | ICLR 2025 | NR | `DF` | `Rule` | [📄 Paper](https://openreview.net/forum?id=rUvCIvI4eB) · [arXiv](https://arxiv.org/abs/2410.07087) |
| 32 | **UAV-ON** — UAV-ON: A Benchmark for Open-World Object Goal Navigation with Aerial Agents | ACM MM 2025 | NR | `DF` | `Rule` | [📄 Paper](https://doi.org/10.1145/3746027.3758251) · [arXiv](https://arxiv.org/abs/2508.00288) |
| 33 | **VisualAgentBench** — VisualAgentBench: Towards Large Multimodal Models as Visual Foundation Agents | ICLR 2025 | NR | `DF` | `Rule` | [📄 Paper](https://openreview.net/forum?id=2snKOc7TVp) · [arXiv](https://arxiv.org/abs/2408.06327) · [💻 Code](https://github.com/THUDM/VisualAgentBench) |
| 34 | **VLABench** — VLABench: A Large-Scale Benchmark for Language-Conditioned Robotics Manipulation with Long-Horizon Reasoning Tasks | ICCV 2025 | Text | `DF` | `Rule` | [📄 Paper](https://doi.org/10.1109/ICCV51701.2025.01037) · [arXiv](https://arxiv.org/abs/2412.18194) |
| 35 | **VLN-CE-Isaac** — NaVILA: Legged Robot Vision-Language-Action Model for Navigation | RSS 2025 | NR | `DF` | `Rule` | [📄 Paper](https://doi.org/10.15607/rss.2025.xxi.018) · [arXiv](https://arxiv.org/abs/2412.04453) |
| 36 | **Bench2Drive** — Bench2Drive: Towards Multi-Ability Benchmarking of Closed-Loop End-To-End Autonomous Driving | NeurIPS (D&B) 2024 | Image | `DF` | `Rule` | [📄 Paper](https://arxiv.org/abs/2406.03877) |
| 37 | **OpenEQA** — OpenEQA: Embodied Question Answering in the Era of Foundation Models | CVPR 2024 | Video / Text | `FREE` | `LLM` | [📄 Paper](https://doi.org/10.1109/CVPR52733.2024.01560) · [💻 Code](https://github.com/facebookresearch/open-eqa) |

### A3: Regime II — Medicine & Nutrition (12)

| # | Benchmark | Venue | Modality | Output | Eval | Links |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | **DiningBench** — DiningBench: A Hierarchical Multi-view Benchmark for Perception and Reasoning in the Dietary Domain | ACL 2026 | Image / Text | `MC DF FREE` | `Rule/LLM` | [📄 Paper](https://doi.org/10.18653/v1/2026.acl-long.1630) · [arXiv](https://arxiv.org/abs/2604.10425) · [💻 Code](https://github.com/meituan/DiningBench) |
| 2 | **OmniBrainBench** — OmniBrainBench: A Comprehensive Multimodal Benchmark for Brain Imaging Analysis Across Multi-stage Clinical Tasks | CVPR 2026 | Image | `MC FREE` | `Rule/LLM` | [📄 Paper](https://arxiv.org/abs/2511.00846) |
| 3 | **Asclepius** — Asclepius: A Spectrum Evaluation Benchmark for Medical Multi-Modal Large Language Models | ACL 2025 | Image / Text | `BI MC FREE` | `Rule/LLM` | [📄 Paper](https://doi.org/10.18653/v1/2025.acl-long.1178) · [arXiv](https://arxiv.org/abs/2402.11217) |
| 4 | **ChestAgentBench** — MedRAX: Medical Reasoning Agent for Chest X-ray | ICML 2025 | Image / Text | `MC` | `Rule` | [📄 Paper](https://proceedings.mlr.press/v267/fallahpour25a.html) · [arXiv](https://arxiv.org/abs/2502.02673) · [💻 Code](https://github.com/bowang-lab/MedRAX) |
| 5 | **MedAgentBoard** — MedAgentBoard: Benchmarking Multi-Agent Collaboration with Conventional Methods for Diverse Medical Tasks | NeurIPS (D&B) 2025 | NR | `MC DF FREE` | `Human/Rule/LLM` | [📄 Paper](https://doi.org/10.52202/085713-4851) · [arXiv](https://arxiv.org/abs/2505.12371) |
| 6 | **MediConfusion** — MediConfusion: Can you trust your AI radiologist? Probing the reliability of multimodal medical foundation models | ICLR 2025 | Image | `MC` | `Rule` | [📄 Paper](https://arxiv.org/abs/2409.15477) |
| 7 | **MedXpertQA** — MedXpertQA: Benchmarking Expert-Level Medical Reasoning and Understanding | ICML 2025 | Image / Text | `MC` | `Rule` | [📄 Paper](https://proceedings.mlr.press/v267/zuo25a.html) · [arXiv](https://arxiv.org/abs/2501.18362) · [💻 Code](https://github.com/TsinghuaC3I/MedXpertQA) |
| 8 | **MTBBench** — MTBBench: A Multimodal Sequential Clinical Decision-Making Benchmark in Oncology | NeurIPS (D&B) 2025 | Image | `BI MC` | `Rule` | [📄 Paper](https://doi.org/10.52202/085713-0368) · [arXiv](https://arxiv.org/abs/2511.20490) |
| 9 | **SlideBench** — SlideChat: A Large Vision-Language Assistant for Whole-Slide Pathology Image Understanding | CVPR 2025 | Image | `MC FREE` | `Rule/LLM` | [📄 Paper](https://doi.org/10.1109/CVPR52734.2025.00484) · [arXiv](https://arxiv.org/abs/2410.11761) |
| 10 | **CARES** — CARES: A Comprehensive Benchmark of Trustworthiness in Medical Vision Language Models | NeurIPS (D&B) 2024 | Image | `BI MC FREE` | `Rule/LLM` | [📄 Paper](https://doi.org/10.52202/079017-4455) · [arXiv](https://arxiv.org/abs/2406.06007) |
| 11 | **GMAI-MMBench** — GMAI-MMBench: A Comprehensive Multimodal Evaluation Benchmark Towards General Medical AI | NeurIPS (D&B) 2024 | Image | `MC` | `Rule` | [📄 Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/ab7e02fd60e47e2a379d567f6b54f04e-Abstract-Datasets_and_Benchmarks_Track.html) · [arXiv](https://arxiv.org/abs/2408.03361) · [💻 Code](https://github.com/uni-medical/GMAI-MMBench) |
| 12 | **OmniMedVQA** — OmniMedVQA: A New Large-Scale Comprehensive Evaluation Benchmark for Medical LVLM | CVPR 2024 | Image / Text | `MC` | `Rule` | [📄 Paper](https://doi.org/10.1109/CVPR52733.2024.02093) · [arXiv](https://arxiv.org/abs/2402.09181) · [💻 Code](https://github.com/OpenGVLab/Multi-Modality-Arena) |

### A4: Regime II — Geographic Observation & Agriculture (6)

| # | Benchmark | Venue | Modality | Output | Eval | Links |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | **Earth-Bench** — Earth-Agent: Unlocking the Full Landscape of Earth Observation with Agents | ICLR 2026 | Text / Image | `MC DF` | `Rule` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/5b4a459db23e6db9be2a128380953d96-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2509.23141) · [💻 Code](https://github.com/opendatalab/Earth-Agent) |
| 2 | **AgroBench** — AgroBench: Vision-Language Model Benchmark in Agriculture | ICCV 2025 | Image / Text | `MC` | `Rule` | [📄 Paper](https://doi.org/10.1109/ICCV51701.2025.00716) · [arXiv](https://arxiv.org/abs/2507.20519) |
| 3 | **UrBench** — UrBench: A Comprehensive Benchmark for Evaluating Large Multimodal Models in Multi-View Urban Scenarios | AAAI 2025 | Image / Text | `MC DF` | `Rule` | [📄 Paper](https://doi.org/10.1609/aaai.v39i10.33163) · [arXiv](https://arxiv.org/abs/2408.17267) |
| 4 | **CDDM** — A Multimodal Benchmark Dataset and Model for Crop Disease Diagnosis | ECCV 2024 | Image / Text | `DF FREE` | `Rule/LLM` | [📄 Paper](https://doi.org/10.1007/978-3-031-73016-0_10) · [arXiv](https://arxiv.org/abs/2503.06973) |
| 5 | **LHRS-Bench** — LHRS-Bot: Empowering Remote Sensing with VGI-Enhanced Large Multimodal Language Model | ECCV 2024 | Image / Text | `MC` | `Rule` | [📄 Paper](https://doi.org/10.1007/978-3-031-72904-1_26) · [arXiv](https://arxiv.org/abs/2402.02544) · [💻 Code](https://github.com/NJU-LHRS/LHRS-Bot) |
| 6 | **VRSBench** — VRSBench: A Versatile Vision-Language Benchmark Dataset for Remote Sensing Image Understanding | NeurIPS (D&B) 2024 | Image | `BI DF FREE` | `Rule/LLM` | [📄 Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/05b7f821234f66b78f99e7803fffa78a-Abstract-Datasets_and_Benchmarks_Track.html) · [arXiv](https://arxiv.org/abs/2406.12384) · [💻 Code](https://github.com/lx709/VRSBench) |

### A5: Regime II — AI for Science, Research & Engineering (14)

| # | Benchmark | Venue | Modality | Output | Eval | Links |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | **MechVQA** — MechVQA: Benchmarking and Enhancing Multimodal LLMs on Comprehensive Mechanical Drawing Understanding | ICML 2026 | Image / Text | `DF FREE` | `LLM` | [📄 Paper](https://proceedings.mlr.press/v306/kou26c.html) · [arXiv](https://arxiv.org/abs/2605.30794) |
| 2 | **MoSciBench** — Towards Multimodal Data-Driven Scientific Discovery Powered by LLM Agents | ICLR 2026 | Image | `MC DF` | `Rule` | [📄 Paper](https://openreview.net/forum?id=MoSciBench2026) |
| 3 | **BlenderGym** — BlenderGym: Benchmarking Foundational Model Systems for Graphics Editing | CVPR 2025 | Image | `DF` | `Rule` | [📄 Paper](https://doi.org/10.1109/CVPR52734.2025.01731) · [arXiv](https://arxiv.org/abs/2504.01786) |
| 4 | **DesignQA** — DesignQA: A Multimodal Benchmark for Evaluating Large Language Models' Understanding of Engineering Documentation | JCISE 2025 | Image / Text | `BI DF FREE` | `Rule` | [📄 Paper](https://doi.org/10.1115/1.4067333) · [arXiv](https://arxiv.org/abs/2404.07917) · [💻 Code](https://github.com/anniedoris/design_qa) |
| 5 | **DSBench** — DSBench: How Far Are Data Science Agents from Becoming Data Science Experts? | ICLR 2025 | NR | `MC DF` | `Rule/LLM` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/50e9ad960ae78b741a6b4fea533f2eaf-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2409.07703) |
| 6 | **MaCBench** — Probing the limitations of multimodal language models for chemistry and materials research | Nature Comput. Sci. 2025 | Image | `MC DF` | `Rule` | [📄 Paper](https://doi.org/10.1038/s43588-025-00836-3) · [arXiv](https://arxiv.org/abs/2411.16955) |
| 7 | **MLR-Bench** — MLR-Bench: Evaluating AI Agents on Open-Ended Machine Learning Research | NeurIPS 2025 | Image | `FREE` | `LLM` | [📄 Paper](https://arxiv.org/abs/2505.19955) |
| 8 | **MMAD** — MMAD: A Comprehensive Benchmark for Multimodal Large Language Models in Industrial Anomaly Detection | ICLR 2025 | Image | `MC` | `Rule` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/d91ffbe9c126765755ff52d36b715683-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2410.09453) |
| 9 | **MMArt-Bench** — JarvisArt: Liberating Human Artistic Creativity via an Intelligent Photo Retouching Agent | NeurIPS 2025 | Image | `FREE` | `Human/Rule/LLM` | [📄 Paper](https://doi.org/10.52202/085713-1736) · [arXiv](https://arxiv.org/abs/2506.17612) |
| 10 | **PaperBench** — PaperBench: Evaluating AI's Ability to Replicate AI Research | ICML 2025 | Image | `DF FREE` | `Rule/LLM` | [📄 Paper](https://arxiv.org/abs/2504.01848) |
| 11 | **ScienceAgentBench** — ScienceAgentBench: Toward Rigorous Assessment of Language Agents for Data-Driven Scientific Discovery | ICLR 2025 | Image | `DF` | `Rule/LLM` | [📄 Paper](https://arxiv.org/abs/2410.05080) |
| 12 | **SWE-bench Multimodal** — SWE-bench Multimodal: Do AI Systems Generalize to Visual Software Domains? | ICLR 2025 | Image / Text | `DF` | `Rule` | [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/07d6332ae36730707fddddba736d7b6c-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2410.03859) |
| 13 | **CORE-Bench** — CORE-Bench: Fostering the Credibility of Published Research Through a Computational Reproducibility Agent Benchmark | TMLR 2024 | NR | `DF` | `Rule` | [📄 Paper](https://openreview.net/forum?id=BsMMc4MEGS) · [arXiv](https://arxiv.org/abs/2409.11363) |
| 14 | **SciFIBench** — SciFIBench: Benchmarking Large Multimodal Models for Scientific Figure Interpretation | NeurIPS 2024 | Image | `MC` | `Rule` | [📄 Paper](https://arxiv.org/abs/2405.08807) |

### A6: Regime II — Education & Social Judgment (8)

| # | Benchmark | Venue | Modality | Output | Eval | Links |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | **HumanSense** — HumanSense: From Multimodal Perception to Empathetic Context-Aware Responses Through Reasoning MLLMs | AAAI 2026 | Video / Audio / Text | `MC` | `Rule` | [📄 Paper](https://doi.org/10.1609/aaai.v40i30.39685) · [arXiv](https://arxiv.org/abs/2508.10576) |
| 2 | **AICD** — From Imitation to Innovation: The Emergence of AI's Unique Artistic Styles and the Challenge of Copyright Protection | ICCV 2025 | Image / Text | `BI FREE` | `Human/Rule` | [📄 Paper](https://doi.org/10.1109/ICCV51701.2025.01764) · [arXiv](https://arxiv.org/abs/2507.04769) |
| 3 | **ArtMentor** — ArtMentor: AI-Assisted Evaluation of Artworks to Explore Multimodal Large Language Models Capabilities | CHI 2025 | Image | `DF FREE` | `Human/Rule` | [📄 Paper](https://doi.org/10.1145/3706598.3713274) · [arXiv](https://arxiv.org/abs/2502.13832) |
| 4 | **EduVidQA** — EduVidQA: Generating and Evaluating Long-form Answers to Student Questions based on Lecture Videos | EMNLP 2025 | Video / Text | `FREE` | `Rule/LLM` | [📄 Paper](https://doi.org/10.18653/v1/2025.emnlp-main.1760) · [arXiv](https://arxiv.org/abs/2509.24120) |
| 5 | **EssayJudge** — EssayJudge: A Multi-Granular Benchmark for Assessing Automated Essay Scoring Capabilities of Multimodal Large Language Models | ACL Findings 2025 | Image | `DF` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2025.findings-acl.329) · [arXiv](https://arxiv.org/abs/2502.11916) |
| 6 | **MuMA-ToM** — MuMA-ToM: Multi-modal Multi-Agent Theory of Mind | AAAI 2025 | Video | `MC` | `Rule` | [📄 Paper](https://doi.org/10.1609/aaai.v39i2.32142) · [arXiv](https://arxiv.org/abs/2408.12574) |
| 7 | **MM-Soc** — MM-Soc: Benchmarking Multimodal Large Language Models in Social Media Platforms | ACL Findings 2024 | Image | `BI MC DF FREE` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2024.findings-acl.370) · [arXiv](https://arxiv.org/abs/2402.14154) · [💻 Code](https://github.com/claws-lab/MMSoc.git) |
| 8 | **MMToM-QA** — MMToM-QA: Multimodal Theory of Mind Question Answering | ACL 2024 | Video / Text | `MC` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2024.acl-long.851) · [arXiv](https://arxiv.org/abs/2401.08743) |

### A7: Regime II — Finance & Commerce (3)

| # | Benchmark | Venue | Modality | Output | Eval | Links |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | **MultiFinBen** — MultiFinBen: Benchmarking Large Language Models for Multilingual and Multimodal Financial Application | ACL 2026 | Image | `DF FREE` | `Human/Rule` | [📄 Paper](https://doi.org/10.18653/v1/2026.acl-long.770) · [arXiv](https://arxiv.org/abs/2506.14028) |
| 2 | **ECom-Bench** — ECom-Bench: Can LLM Agent Resolve Real-World E-commerce Customer Support Issues? | EMNLP 2025 | NR | `DF` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2025.emnlp-industry.19) · [arXiv](https://arxiv.org/abs/2507.05639) · [💻 Code](https://github.com/XiaoduoAILab/ECom-Bench) |
| 3 | **FinMME** — FinMME: Benchmark Dataset for Financial Multi-Modal Reasoning Evaluation | ACL 2025 | Image / Text | `MC DF` | `Rule` | [📄 Paper](https://doi.org/10.18653/v1/2025.acl-long.1426) · [arXiv](https://arxiv.org/abs/2505.24714) · [💻 Code](https://github.com/luo-junyu/FinMME) |
