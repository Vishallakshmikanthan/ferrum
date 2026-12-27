export const PRODUCT = {
  name: 'FERRUM',
  version: 'v0.1.0',
  taglinePrimary: 'Intelligence. Forged in Rust.',
  taglineSecondary: 'A new layer of AI execution.',
  subtitle: 'A Rust-native LLM inference runtime.',
  closingLine: 'An open-source exploration of the future of AI inference.',
  repoUrl: 'github.com/Vishallakshmikanthan/ferrum',
  license: 'MIT / Apache-2.0',
} as const;

export const HARDWARE = {
  gpu: 'NVIDIA GeForce RTX 5070 Laptop GPU',
  gpuShort: 'RTX 5070 Laptop',
  arch: 'sm_120',
  computeCapability: '12.0',
  vramGib: 7.93,
  vramMib: 8123.44,
  sms: 36,
  warpSize: 32,
  l2Mib: 32,
  theoreticalBwGbps: 384.03,
  empiricalBwGbps: 317.73,
  cudaToolkit: 'CUDA 13.5',
  driver: '616.56 (Driver API 13.4)',
  rust: 'rustc 1.101.0',
  cpu: 'Intel Core Ultra 7 255HX',
  os: 'Windows 11 (x86_64 · WDDM)',
} as const;

export const MODEL = {
  id: 'Qwen/Qwen2.5-0.5B-Instruct',
  shortName: 'Qwen2.5-0.5B-Instruct',
  revision: '7ae55760',
  license: 'Apache-2.0',
  paramsExact: 494_032_768,
  paramsDisplay: '494M',
  tensors: 290,
  weightMib: 942.32,
  dtype: 'BF16',
  layers: 24,
  hiddenSize: 896,
  intermediateSize: 4864,
  qHeads: 14,
  kvHeads: 2,
  gqaRatio: 7,
  headDim: 64,
  vocabSize: 151_936,
  ropeTheta: 1_000_000,
  kvBytesPerTokenBf16: 12_288,
  kvKibPerTokenBf16: 12,
  blockSize: 16,
} as const;

export const REAL_PIPELINE_TRACE = {
  promptText: 'Explain GPU programming.',
  promptTokens: [
    {text: 'Ex', id: 840},
    {text: 'plain', id: 20772},
    {text: ' GPU', id: 22670},
    {text: ' programming', id: 15473},
    {text: '.', id: 13},
  ],
  outputTokens: [
    {text: 'GPU', id: 49891, prob: 0.74},
    {text: ' programming', id: 15473, prob: 0.89},
    {text: ' refers', id: 19257, prob: 0.58},
    {text: ' to', id: 311, prob: 0.96},
    {text: ' the', id: 279, prob: 0.82},
    {text: ' use', id: 990, prob: 0.71},
    {text: ' of', id: 315, prob: 0.94},
    {text: ' graphics', id: 14181, prob: 0.68},
    {text: ' processing', id: 8692, prob: 0.98},
    {text: ' units', id: 8153, prob: 0.97},
  ],
  topCandidatesStep0: [
    {token: 'GPU', id: 49891, prob: 0.74},
    {token: 'Graphics', id: 31995, prob: 0.11},
    {token: 'A', id: 32, prob: 0.06},
    {token: 'Parallel', id: 47218, prob: 0.04},
    {token: 'The', id: 785, prob: 0.03},
  ],
} as const;

export interface ArchitectureLayer {
  index: number;
  name: string;
  crate: string;
  detail: string;
  safety: string;
  accent: 'rust' | 'steel' | 'titanium';
}

export const ARCHITECTURE_LAYERS: ArchitectureLayer[] = [
  {
    index: 1,
    name: 'Developer Interface',
    crate: 'ferrum-cli · openai SDK',
    detail: 'doctor · model fetch/inspect · run · serve · bench',
    safety: '#![forbid(unsafe_code)]',
    accent: 'titanium',
  },
  {
    index: 2,
    name: 'Rust API Server',
    crate: 'ferrum-server · Axum HTTP/SSE',
    detail: '127.0.0.1:8080 · X-Ferrum-Tenant · 503 backpressure',
    safety: '#![forbid(unsafe_code)]',
    accent: 'rust',
  },
  {
    index: 3,
    name: 'Scheduler & Paged KV',
    crate: 'ferrum-scheduler · ferrum-kv',
    detail: 'Continuous batching · chunked prefill · CoW prefix cache',
    safety: '#![forbid(unsafe_code)]',
    accent: 'rust',
  },
  {
    index: 4,
    name: 'Transformer Engine',
    crate: 'ferrum-engine · CudaQwen2Engine',
    detail: '24L Qwen2 GQA · CUDA Graphs [1,2,4,8] · W8/W4 · Speculative',
    safety: '#![forbid(unsafe_code)]',
    accent: 'rust',
  },
  {
    index: 5,
    name: 'Model & Tokenizer',
    crate: 'ferrum-model · Safetensors',
    detail: '290-tensor schema check · zero remote code execution',
    safety: '#![forbid(unsafe_code)]',
    accent: 'titanium',
  },
  {
    index: 6,
    name: 'Tensor & CUDA Backend',
    crate: 'ferrum-tensor · ferrum-cuda',
    detail: 'RAII streams/events · cuBLASLt autotune · Split-K CUBINs',
    safety: 'Audited FFI boundary',
    accent: 'steel',
  },
  {
    index: 7,
    name: 'NVIDIA GPU Hardware',
    crate: 'RTX 5070 · sm_120 · 36 SMs',
    detail: '8 GiB GDDR7 · 317.73 GB/s empirical · 0 sanitizer findings',
    safety: 'Native Blackwell CUBIN',
    accent: 'steel',
  },
];

export const VERIFIED_METRICS = {
  testsTotal: 243,
  testsCpu: 108,
  testsCuda: 122,
  testsDistributed: 13,
  clippyWarnings: 0,
  sanitizerFindings: 0,
  kvLeaks: 0,
  graphDecodeB1TokSec: 191.1,
  graphDecodeB8TokSec: 1024.3,
  graphMaxLogitDiff: 0.0,
  hostDispatchReductionX: 147,
  hostDispatchBeforeUs: 3494.8,
  hostDispatchAfterUs: 23.8,
  splitKSpeedupX: 9.57,
  hfEagerB1SpeedupX: 4.93,
  hfEagerB8SpeedupX: 3.13,
  w4a16B1TokSec: 423.3,
  w4a16B1SpeedupX: 1.7,
  speculativeW8SpeedupX: 1.18,
  cliDirectTokSecP04: 138.5,
  cliDirectTokSecLive: 140.9,
  p04HttpTtftMs: 10.87,
  p07HttpTtftC1Ms: 6.3,
  p07HttpTtftC8Ms: 23.3,
  serveConcurrencySweep: [
    {c: 1, p06OutSec: 111.1, p07OutSec: 201.9, ttftMs: 6.3, tpotMs: 4.91},
    {c: 2, p06OutSec: 219.2, p07OutSec: 351.2, ttftMs: 13.0, tpotMs: 5.43},
    {c: 4, p06OutSec: 380.5, p07OutSec: 587.7, ttftMs: 14.6, tpotMs: 6.63},
    {c: 8, p06OutSec: 637.3, p07OutSec: 895.2, ttftMs: 23.3, tpotMs: 8.59},
  ],
  decodeLadder: [
    {stage: 'HF Eager (B=1)', tokSec: 38.7, note: 'External PyTorch 2.12'},
    {stage: 'P06 Eager (B=1)', tokSec: 105.1, note: 'Ragged paged baseline'},
    {stage: 'P07 Graph (B=1)', tokSec: 191.1, note: 'BF16 CUDA Graph (0 diff)'},
    {stage: 'P08 W4A16 (B=1)', tokSec: 423.3, note: 'Fused INT4 (B=8 regresses)'},
  ],
  blackwellProbes: {
    fp8Tflops: 94.52,
    nvfp4Tflops: 129.06,
  },
} as const;

export type RoadmapStatus = 'SHIPPED' | 'ALPHA' | 'PLANNED';

export interface RoadmapItem {
  id: string;
  title: string;
  status: RoadmapStatus;
  statusLabel: string;
  summary: string;
  metricOrBlocker: string;
}

export const ROADMAP_ITEMS: RoadmapItem[] = [
  {
    id: 'paged-kv',
    title: 'Paged KV-Cache & Prefix Reuse',
    status: 'SHIPPED',
    statusLabel: 'IMPLEMENTED · v0.1.0',
    summary: '16-token physical blocks, generational handles, CoW & tenant-isolated LRU prefix cache.',
    metricOrBlocker: '98.1% util · 1.42x warm prefill · 0 leaks',
  },
  {
    id: 'continuous-batch',
    title: 'Continuous Batching & CUDA Graphs',
    status: 'SHIPPED',
    statusLabel: 'IMPLEMENTED · v0.1.0',
    summary: 'Iteration-level scheduling, chunked prefill, Split-K FlashDecoding & [1,2,4,8] decode graphs.',
    metricOrBlocker: '895.2 out/s live SSE · 147x lower dispatch',
  },
  {
    id: 'quant-spec',
    title: 'Quantization & Speculative Decoding',
    status: 'SHIPPED',
    statusLabel: 'IMPLEMENTED · v0.1.0',
    summary: 'Fused W8A16/W4A16 kernels, KV rollback & lossless adaptive W8A16 drafting.',
    metricOrBlocker: '423.3 tok/s W4 B=1 · 1.18x W8 draft',
  },
  {
    id: 'cuda-rust',
    title: 'Native CUDA Rust & Lean 4 Proofs',
    status: 'ALPHA',
    statusLabel: 'ALPHA RESEARCH · P09',
    summary: 'Isolated cuda-oxide & cutile-rs kernels with compile-time Lean 4 #[verify] proofs.',
    metricOrBlocker: '341.2 GB/s RMSNorm · cute-rs Linux-only',
  },
  {
    id: 'blackwell-fp8',
    title: 'Native FP8 / NVFP4 Model Path',
    status: 'PLANNED',
    statusLabel: 'PLANNED ROADMAP',
    summary: 'Integrate Blackwell FP8/NVFP4 Tensor Core GEMMs & batch-adaptive W4/BF16 routing end-to-end.',
    metricOrBlocker: 'Probed 94.5 / 129.1 TFLOPS (not yet in model)',
  },
  {
    id: 'distributed',
    title: 'Multi-GPU NIXL / NCCL & New Models',
    status: 'PLANNED',
    statusLabel: 'PLANNED · HARDWARE-GATED',
    summary: 'Real >=2 GPU disaggregated P/D serving, NCCL TP, Llama/Mistral families & Linux GPU containers.',
    metricOrBlocker: 'Loopback TCP verified · multi-GPU BLOCKED on 1-GPU laptop',
  },
];
