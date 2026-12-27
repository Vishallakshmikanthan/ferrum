export interface CodeLine {
  text: string;
  highlight?: boolean;
}

export const REAL_CODE = {
  rustGraphSafe: {
    file: 'crates/ferrum-cuda/src/graph.rs',
    language: 'RUST',
    badge: 'RAII CUDA GRAPHS',
    lines: [
      {text: 'pub fn instantiate_with_bindings('},
      {text: '    &self,'},
      {text: '    captured_bindings: Vec<(u64, usize)>,'},
      {text: ') -> Result<CudaGraphExec> {'},
      {text: '    self.ctx.make_current()?;', highlight: true},
      {text: '    // SAFETY: `self.raw` is a live captured CUgraph.'},
      {text: '    let exec = unsafe { self.ctx.api().graph_instantiate(self.raw, 0)? };', highlight: true},
      {text: '    Ok(CudaGraphExec { raw: exec, node_count: self.node_count,'},
      {text: '        captured_bindings, ctx: Arc::clone(&self.ctx) })'},
      {text: '}'},
    ] as CodeLine[],
  },
  rustKvAllocator: {
    file: 'crates/ferrum-kv/src/allocator.rs',
    language: 'RUST',
    badge: '#![forbid(unsafe_code)]',
    lines: [
      {text: '#![forbid(unsafe_code)]', highlight: true},
      {text: 'pub struct BlockHandle {'},
      {text: '    pub block_id: BlockId,'},
      {text: '    pub generation: BlockGeneration, // ABA-safe'},
      {text: '}'},
      {text: 'pub trait CompletionFence: Send + Sync {'},
      {text: '    fn is_complete(&self) -> Result<bool>;', highlight: true},
      {text: '    fn wait(&self) -> Result<()>;'},
      {text: '}'},
    ] as CodeLine[],
  },
  cudaFusedRmsNorm: {
    file: 'kernels/cuda/fused_ops.cu',
    language: 'CUDA C++',
    badge: 'sm_120 CUBIN',
    lines: [
      {text: 'template <typename T>'},
      {text: '__device__ void fused_add_rms_norm_impl('},
      {text: '    T* __restrict__ h, const T* __restrict__ residual,'},
      {text: '    const T* __restrict__ weight, T* __restrict__ out,'},
      {text: '    unsigned long long hidden, float eps) {'},
      {text: '  float updated = fo_to_f32(h_row[col]) + fo_to_f32(res_row[col]);', highlight: true},
      {text: '  local_sq += updated * updated;'},
      {text: '  float sum_sq = fo_block_reduce_sum(local_sq, smem);', highlight: true},
      {text: '  float inv_rms = rsqrtf(sum_sq / (float)hidden + eps);', highlight: true},
      {text: '  out_row[col] = fo_from_f32<T>(val * inv_rms * w);'},
      {text: '}'},
    ] as CodeLine[],
  },
  cudaSplitKAttention: {
    file: 'kernels/cuda/paged_attention.cu',
    language: 'CUDA C++',
    badge: '9.57x SPLIT-K',
    lines: [
      {text: '__device__ __forceinline__ float pa_warp_reduce_sum(float val) {'},
      {text: '  for (int offset = 16; offset > 0; offset >>= 1)'},
      {text: '    val += __shfl_down_sync(0xffffffffu, val, offset);', highlight: true},
      {text: '  return val;'},
      {text: '}'},
      {text: 'extern "C" __global__ void ferrum_paged_gqa_attention_splitk_f32('},
      {text: '  const float* __restrict__ q, const float* __restrict__ k_pool,'},
      {text: '  const unsigned int* __restrict__ flat_block_tables,', highlight: true},
      {text: '  float* __restrict__ partial_m, float* __restrict__ partial_acc)'},
    ] as CodeLine[],
  },
  cudaQuantGemv: {
    file: 'kernels/cuda/quant_gemm.cu',
    language: 'CUDA C++',
    badge: 'FUSED W8A16/W4A16',
    lines: [
      {text: 'constexpr int WARPS_PER_BLOCK = 4;'},
      {text: 'int warp_id = threadIdx.x >> 5; int lane = threadIdx.x & 31;'},
      {text: 'uint64_t n = (uint64_t)blockIdx.x * WARPS_PER_BLOCK + warp_id;', highlight: true},
      {text: '// Coalesced 4-byte vectorized weight loads (128 int8/warp)'},
      {text: 'const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_row);', highlight: true},
      {text: 'acc[m] += warp_reduce_sum_32(dot) * scales[n];', highlight: true},
    ] as CodeLine[],
  },
  pythonOpenAiClient: {
    file: 'python/client/ferrum_client.py',
    language: 'PYTHON',
    badge: 'OPENAI SDK 3.76',
    lines: [
      {text: 'from openai import OpenAI'},
      {text: ''},
      {text: 'client = OpenAI(', highlight: true},
      {text: '    base_url="http://127.0.0.1:8080/v1",', highlight: true},
      {text: '    api_key="local",'},
      {text: ')'},
      {text: 'stream = client.chat.completions.create('},
      {text: '    model="ferrum-local",'},
      {text: '    messages=[{"role": "user", "content": "Explain GPU programming."}],', highlight: true},
      {text: '    max_tokens=48, temperature=0.0, stream=True,'},
      {text: '    extra_headers={"X-Ferrum-Tenant": "alice"},'},
      {text: ')'},
      {text: 'for chunk in stream:'},
      {text: '    print(chunk.choices[0].delta.content or "", end="", flush=True)', highlight: true},
    ] as CodeLine[],
  },
} as const;

export const REAL_TERMINAL_COMMANDS = {
  doctorCmd: 'ferrum doctor --require-gpu',
  doctorOut: [
    'FERRUM v0.1.0 (windows/x86_64, cuda_feature=true)',
    '  CUDA Driver API : AVAILABLE (Driver API 13.4, 1 device)',
    '  GPU 0           : NVIDIA GeForce RTX 5070 Laptop GPU',
    '  Architecture    : CC 12.0 (sm_120) | 36 SMs | warp 32 | L2 32 MiB',
    '  Usable VRAM     : 7.93 GiB (8123.44 MiB) | WDDM/Standard',
  ],
  inspectCmd: 'ferrum model inspect models/qwen2.5-0.5b-instruct',
  inspectOut: [
    '  Architecture    : qwen2 (24 layers, hidden=896, ffn=4864, vocab=151936)',
    '  Attention       : 14 Q heads, 2 KV heads (GQA 7:1, head_dim=64)',
    '  Weights         : 290 tensors, 494,032,768 params, bf16 (942.32 MiB)',
    '  KV Cost / Tok   : 12,288 B (12 KiB/tok bf16) · LICENSE: Apache-2.0',
  ],
  serveCmd:
    'ferrum serve --model models/qwen2.5-0.5b-instruct --backend cuda --dtype bf16 --port 8080',
  serveOut: [
    '  Loading 290 BF16 tensors on cuda:0 (RTX 5070 sm_120)...',
    '  Paged KV Pool   : block_size=16 · continuous batching · CUDA Graphs [1,2,4,8]',
    '  Listening       : http://127.0.0.1:8080 (loopback-only · OpenAI subset)',
  ],
  streamResponseText:
    'GPU programming refers to the use of graphics processing units (GPUs) to perform tasks that would be computationally intensive on a CPU. GPUs are designed to handle complex mathematical operations and data processing tasks in parallel.',
} as const;
